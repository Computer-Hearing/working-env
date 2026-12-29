# Working Env

A small environment for audio classification experiments. Keep the model in your
notebook and reuse the data pipeline, training loop, evaluation, and export.

## Start here

```bash
python -m pip install -r src/requirements.txt
```

- [01 quickstart](notebooks/01%20quickstart.ipynb): one CPU epoch using synthetic spectrograms, no download required.
- [02 road surface RNN](notebooks/02%20road%20surface%20RNN.ipynb): the real road-surface template. Use the existing `mel_dataset.npz` from Google Drive or Kaggle; the notebook also offers an opt-in Drive download with `gdown`.

```python
from src.working_env import AudioEnvironment

env = AudioEnvironment("road_surface", seed=42)
env.help()  # Also: env.help("data"), "training", "export", or "run".
env.data.set_classes(3).load_npz("mel_dataset.npz", layout="sequence")

model = MyAudioRNN(num_classes=env.data.num_classes)  # Your torch.nn.Module.
run = env.training.fit(model, max_epochs=30)
run.plot_history()  # Train/validation loss, accuracy, and F1 from CSV logs.
print(run.test_best())
print(run.export_best("artefacts", name="rs_rnn_1"))
```

`fit()` checks the model against a real batch before training. By default it
writes CSV logs and keeps the best checkpoint by validation macro F1. Use
`run.best_checkpoint`, `run.log_dir` and `run.predict_best()` to inspect the run.
Evaluation and export load the best checkpoint, not the last epoch. Export
writes a `.pth` and a Triton model repository under `artefacts/triton/`. The
ONNX model accepts preprocessed spectrograms, not audio files.

## Declare the task, then load the data

| Classification | Declaration | Targets | Model output |
| --- | --- | --- | --- |
| Single multiclass | `set_classes(3)` | IDs or one-hot rows | Raw logits `[B, 3]` |
| Two multiclass heads | `set_classes(category=5, target=7)` | IDs or one-hot rows per head | Tuple in declaration order or dict by head name |
| Multilabel | `set_classes(tags=Task(3, "multilabel"))` | Binary multi-hot rows `[N, 3]` | Raw logits `[B, 3]` |

Import `Task` from `src.working_env`. Multiclass and multilabel heads can coexist;
they use cross entropy and binary cross entropy respectively. For multiple heads
`val_f1` is the mean of the per-head F1 scores, and `val_<head>_f1` is available
for checkpoint selection.

```python
env = AudioEnvironment("category_and_target")
env.data.set_classes(category=5, target=7)
env.data.load_npz(
    "spectrograms.npz", features_key="array1",
    labels_key={"category": "array2", "target": "array3"},
)
```

- `load_npz()` reads ready mel spectrograms `[N, mel, time]` or `[N, 1, mel, time]`. The default keys for a single task are `X` and `y`.
- `load_audio()` reads an NPZ manifest with a `paths` array and label arrays. It resolves relative paths against the manifest directory (or `audio_dir`), converts audio to mel features on CPU, and can apply a waveform `transform` on train only.
- `layout="conv"` yields `[B, 1, mel, time]`; `"sequence"` yields `[B, time, mel]`; `"mel"` yields `[B, mel, time]`.
- Mean and standard deviation are computed only from training examples unless you supply `normalization=(mean, std)`. `val_size` is a fraction of the examples left after the test split.

### Load predefined train, validation, and test splits

```python
from pathlib import Path

root = Path("../transport_logmel_npz")  # From the repository directory.
env = AudioEnvironment("transport", seed=42)
data = env.data.set_classes(16).load_npz_splits(
    root / "train.npz", root / "val.npz", root / "test.npz", layout="conv",
)
print(data.class_names["logits"])
```

Each archive uses `data` for spectrograms, `labels` for labels, and `names` for
an ordered string array of class names. All three archives must agree on the
spectrogram shape and class order. The loader does not re-split the data and
computes normalization from train only unless you supply `(mean, std)`. Use
`set_classes(15)` with `transport_logmel_npz_no_nothing`. For other archives,
override `features_key`, `labels_key`, or `names_key`; use `names_key=None` if
there is no class-name array. For multiple heads, `labels_key` and `names_key`
can map head names to archive keys.

### Choose spectrogram augmentation

```python
from torchaudio.transforms import TimeMasking

# Use a fresh environment when changing the dataset or augmentation.
env = AudioEnvironment("transport_time_mask", seed=42)
data = env.data.set_classes(16).load_npz_splits(
    root / "train.npz", root / "val.npz", root / "test.npz",
    train_transform=TimeMasking(time_mask_param=20),
)
```

Both `load_npz_splits()` and `load_npz()` accept `train_transform`. It takes
and returns a normalized `[mel, time]` tensor of the same shape, before any
layout conversion. A custom transform replaces the default augmentation;
`augment_train` controls the default only when `train_transform` is unset.
Set `augment_train=False` and leave `train_transform` unset to disable all
spectrogram augmentation. Validation and test are never augmented.

Existing `Runner` and `src.projects.*` imports are still available for older notebooks.

```bash
python -m unittest discover -s tests -v
```