import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.working_env import AudioEnvironment, Task


class ToyRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.RNN(4, 8, batch_first=True, bidirectional=True)
        self.head = nn.Linear(16, 3)

    def forward(self, x):
        sequence, _ = self.rnn(x)
        return self.head(sequence.mean(1))


class TwoHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.category = nn.Linear(4, 2)
        self.tags = nn.Linear(4, 3)

    def forward(self, x):
        x = x.mean(dim=(1, 3))
        return {"tags": self.tags(x), "category": self.category(x)}


class AudioEnvironmentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "toy.npz"
        self.x = np.random.default_rng(42).normal(size=(60, 4, 12)).astype(np.float32)
        self.y = np.arange(len(self.x)) % 3
        np.savez(self.path, X=self.x, y=np.eye(3)[self.y], category=self.y % 2, tags=np.eye(3)[self.y])
        self.env = AudioEnvironment("smoke", root_dir=self.root)

    def fit(self, model):
        return self.env.training.fit(model, max_epochs=1, accelerator="cpu", enable_progress_bar=False)

    def test_help_and_train_only_normalization(self):
        with redirect_stdout(StringIO()) as out:
            self.env.help()
            self.env.help("data")
        self.assertIn("set_classes(category=5, target=7)", out.getvalue())
        data = self.env.data.set_classes(3).load_npz(self.path, layout="sequence", data_shape=(4, 8),
                                                     batch_size=8, augment_train=False)
        x, y = next(iter(data.val_dataloader()))
        self.assertEqual(x.shape[1:], (8, 4))
        self.assertEqual(y["logits"].dtype, torch.long)
        train = self.x[data.train_dataset.indices, :, :8]
        np.testing.assert_allclose(data.normalization, (train.mean(), train.std()), rtol=1e-6)
        with self.assertRaises(RuntimeError):
            data.set_classes(4)

    def test_wrong_output_explains_head_and_shape(self):
        self.env.data.set_classes(3).load_npz(self.path)
        with self.assertRaisesRegex(ValueError, "'logits'.*shape"):
            self.fit(nn.Sequential(nn.Flatten(), nn.Linear(48, 2)))

    def test_multitask_with_multilabel_and_named_outputs(self):
        self.env.data.set_classes(category=2, tags=Task(3, "multilabel")).load_npz(self.path, batch_size=8)
        run = self.fit(TwoHeads())
        metrics = run.test_best()
        self.assertIn("test_category_f1", metrics)
        self.assertIn("test_tags_f1", metrics)
        self.assertAlmostEqual(metrics["test_f1"], (metrics["test_category_f1"] + metrics["test_tags_f1"]) / 2)
        pred = run.predict_best()
        self.assertEqual(tuple(pred), ("category", "tags"))
        self.assertEqual(pred["tags"]["pred"].shape[1], 3)

    def test_raw_wave_uses_the_same_head_contract(self):
        wave_path = self.root / "clip.wav"
        signal = (15000 * np.sin(np.arange(4096) / 30)).astype("<i2")
        with wave.open(str(wave_path), "wb") as handle:
            handle.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
            handle.writeframes(signal.tobytes())
        np.savez(self.path, paths=np.repeat(wave_path.name, 60), category=np.tile(["a", "b"], 30), target=self.y)
        data = self.env.data.set_classes(category=2, target=3).load_audio(
            self.path, data_shape=(16, 8), batch_size=4, normalization=(0.0, 1.0),
        )
        x, y = next(iter(data.val_dataloader()))
        self.assertEqual(tuple(x.shape), (4, 1, 16, 8))
        self.assertEqual(tuple(y), ("category", "target"))
        self.assertEqual(data.class_names["category"], ("a", "b"))

    def test_best_checkpoint_and_batched_onnx(self):
        import onnxruntime as ort

        self.env.data.set_classes(3).load_npz(self.path, layout="sequence", batch_size=8)
        model = ToyRNN()
        run = self.fit(model)
        self.assertTrue(run.best_checkpoint.is_file())
        self.assertTrue((Path(run.log_dir) / "metrics.csv").is_file())
        # Export must not use the current, potentially modified, weights.
        with torch.no_grad():
            model.head.bias.add_(100)
        paths = run.export_best(self.root, name="toy_1")
        session = ort.InferenceSession(str(paths["onnx"]), providers=["CPUExecutionProvider"])
        best = ToyRNN().eval()
        best.load_state_dict(torch.load(paths["weights"], weights_only=True))
        self.assertLess(best.head.bias.max().item(), 100)
        x, _ = next(iter(self.env.data.test_dataloader()))
        for batch in (x[:1], x[:3]):
            with torch.no_grad():
                expected = best(batch).numpy()
            actual = session.run(["logits"], {"spectrogram": batch.numpy()})[0]
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-6)
        self.assertIn("max_batch_size: 32", paths["triton_config"].read_text())
        self.assertIn("test_f1", run.test_best())


if __name__ == "__main__":
    unittest.main()
