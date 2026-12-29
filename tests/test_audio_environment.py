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

    def test_npz_splits_preserve_membership_order_and_class_names(self):
        paths = [self.root / f"{split}.npz" for split in ("train", "val", "test")]
        names = ["truck", "car", "tram"]  # Column order need not be alphabetical.
        features = [self.x[:9], self.x[9:13] + 30, self.x[13:19] - 50]
        targets = [self.y[:9], self.y[9:13], self.y[13:19]]
        for path, x, y in zip(paths, features, targets):
            np.savez(path, data=x, labels=np.eye(3)[y], names=names)
        data = self.env.data.set_classes(3).load_npz_splits(*paths, batch_size=16, layout="mel")
        self.assertIn("load_npz_splits", self._data_help())
        self.assertEqual(data.class_names["logits"], tuple(names))
        self.assertEqual([len(d) for d in (data.train_dataset, data.val_dataset, data.test_dataset)], [9, 4, 6])
        self.assertTrue(data.train_dataset.augment)
        mean, std = data.normalization
        np.testing.assert_allclose((mean, std), (features[0].mean(), features[0].std()), rtol=1e-6)
        for loader, original, ids in zip((data.val_dataloader(), data.test_dataloader()), features[1:], targets[1:]):
            x, y = next(iter(loader))
            np.testing.assert_allclose(x.numpy(), (original - mean) / std, rtol=1e-6)
            np.testing.assert_array_equal(y["logits"].numpy(), ids)

    def _data_help(self):
        with redirect_stdout(StringIO()) as out:
            self.env.help("data")
        return out.getvalue()

    def test_npz_splits_reject_mismatched_names_and_shapes(self):
        paths = [self.root / f"{split}.npz" for split in ("train", "val", "test")]
        args = dict(data=self.x[:6], labels=self.y[:6], names=["truck", "car", "tram"])
        for path in paths:
            np.savez(path, **args)
        data = self.env.data.set_classes(3)
        np.savez(paths[1], **{**args, "names": ["car", "truck", "tram"]})
        with self.assertRaisesRegex(ValueError, "val class names and order"):
            data.load_npz_splits(*paths)
        np.savez(paths[1], **args)
        np.savez(paths[2], **{**args, "data": self.x[:6, :, :8]})
        with self.assertRaisesRegex(ValueError, "test spectrogram shape"):
            data.load_npz_splits(*paths)
        self.assertIsNone(data.train_dataset)

    def test_npz_train_transform_replaces_default_and_runs_before_layout(self):
        paths = [self.root / f"{split}.npz" for split in ("train", "val", "test")]
        for path in paths:
            np.savez(path, data=self.x, labels=self.y, names=["truck", "car", "tram"])

        def transform(spec):
            self.assertEqual(tuple(spec.shape), (4, 12))
            return spec.add_(10)

        for split_files in (False, True):
            with self.subTest(split_files=split_files):
                env = AudioEnvironment("transform", root_dir=self.root)
                data = env.data.set_classes(3)
                kwargs = dict(train_transform=transform, layout="sequence", normalization=(2.0, 0.5))
                if split_files:
                    data.load_npz_splits(*paths, **kwargs)
                else:
                    data.load_npz(self.path, **kwargs)
                for dataset, offset in ((data.train_dataset, 10), (data.val_dataset, 0), (data.test_dataset, 0)):
                    expected = ((self.x[dataset.indices[0]] - 2) / 0.5 + offset).T
                    for _ in range(2):
                        x, _ = dataset[0]
                        np.testing.assert_array_equal(x.numpy(), expected)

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
        import matplotlib.pyplot as plt
        import onnxruntime as ort

        self.env.data.set_classes(3).load_npz(self.path, layout="sequence", batch_size=8)
        model = ToyRNN()
        run = self.fit(model)
        self.assertTrue(run.best_checkpoint.is_file())
        self.assertTrue((Path(run.log_dir) / "metrics.csv").is_file())
        figure = run.plot_history(show=False)
        self.addCleanup(plt.close, figure)
        self.assertEqual([ax.get_title() for ax in figure.axes], ["Loss", "Accuracy", "F1"])
        for ax in figure.axes:
            self.assertEqual([line.get_label() for line in ax.lines], ["train", "val"])
            for line in ax.lines:
                np.testing.assert_array_equal(line.get_xdata(), [1])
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
