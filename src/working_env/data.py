"""One Lightning data module for spectrogram archives and audio manifests."""

import re
from pathlib import Path
from types import MappingProxyType

import lightning as L
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .tasks import Task


class _RawMel:
    def __init__(self, base_dir, paths, sample_rate, n_mels, transform):
        import torchaudio

        self.paths = [base_dir / str(path) for path in paths]
        self.sample_rate = sample_rate
        self.transform = transform
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate, n_fft=2048, hop_length=512,
            n_mels=n_mels, f_max=min(16384, sample_rate / 2), pad_mode="constant",
        )
        self.db = torchaudio.transforms.AmplitudeToDB(top_db=80)

    def __len__(self):
        return len(self.paths)

    def __call__(self, i, augment=False):
        import librosa

        wave, sr = librosa.load(self.paths[i], sr=self.sample_rate)
        if augment and self.transform is not None:
            wave = self.transform(samples=wave, sample_rate=sr)
        return self.db(self.mel(torch.as_tensor(wave, dtype=torch.float32)))


class _Samples(Dataset):
    def __init__(self, features, labels, indices, shape, layout, normalization, augment, transform=None):
        self.features, self.labels, self.indices = features, labels, indices
        self.shape, self.layout, self.normalization, self.augment = shape, layout, normalization, augment
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        width = self.shape[1]
        if isinstance(self.features, _RawMel):
            spec = self.features(i, augment=self.augment)[:, :width]
        else:
            spec = torch.as_tensor(self.features[i, :, :width], dtype=torch.float32)
        mean, std = self.normalization
        spec = (spec - mean) / std
        if self.transform is None and self.augment and not isinstance(self.features, _RawMel):
            for axis, size in enumerate(spec.shape):
                for _ in range(2):
                    mask = int(torch.randint(0, min(20, size - 1) + 1, ()))
                    start = int(torch.randint(0, size - mask + 1, ()))
                    spec.narrow(axis, start, mask).zero_()
            spec *= torch.empty(()).uniform_(0.8, 1.2)
        spec = F.pad(spec, (0, width - spec.shape[-1]))
        if self.transform is not None:
            transformed = self.transform(spec)
            if not isinstance(transformed, torch.Tensor) or transformed.shape != spec.shape:
                raise ValueError("train_transform must return a tensor with the same (mel, time) shape.")
            spec = transformed
        if self.layout == "sequence":
            spec = spec.T.contiguous()
        elif self.layout == "conv":
            spec = spec.unsqueeze(0)
        return spec, {name: values[i] for name, values in self.labels.items()}


def _encode(values, task, train, name, class_names=None):
    if task.kind == "multilabel":
        if values.shape != (len(values), task.num_classes) or not np.isin(values, [0, 1]).all():
            raise ValueError(f"Head '{name}' needs a binary matrix [N, {task.num_classes}].")
        return torch.as_tensor(values, dtype=torch.float32), class_names
    if values.ndim == 2 and values.shape[1] == task.num_classes:
        if not (np.isin(values, [0, 1]).all() and (values.sum(axis=1) == 1).all()):
            raise ValueError(f"Head '{name}' needs one-hot rows, not multilabel rows.")
        values = values.argmax(axis=1)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1:
        raise ValueError(f"Head '{name}' needs class IDs or [N, {task.num_classes}] one-hot labels.")
    names = class_names
    if values.dtype.kind in "SU" or (values.dtype.kind == "O" and all(isinstance(v, str) for v in values)):
        values = values.astype(str)
        if names is None:
            names = tuple(np.unique(values[train]).tolist())
        if len(names) != task.num_classes or not np.isin(values, names).all():
            raise ValueError(f"Head '{name}' must use {task.num_classes} known class names.")
        lookup = {value: i for i, value in enumerate(names)}
        values = np.array([lookup[value] for value in values], dtype=np.int64)
    if (values.dtype.kind not in "biuf" or not np.isfinite(values).all()
            or (values < 0).any() or (values >= task.num_classes).any()
            or (values != np.floor(values)).any()):
        raise ValueError(f"Head '{name}' needs integer IDs in [0, {task.num_classes - 1}].")
    return torch.as_tensor(values, dtype=torch.long), names


def _train_stats(features, train, width):
    # Chunk the ready features to avoid materializing another full copy of the archive.
    if isinstance(features, _RawMel):
        batches = (features(i)[:, :width].numpy() for i in train)
    else:
        batches = (features[indices, :, :width] for indices in np.array_split(train, (len(train) + 31) // 32))
    count = total = squares = 0
    for batch in batches:
        batch = np.asarray(batch, dtype=np.float64)
        count += batch.size
        total += batch.sum()
        squares += np.square(batch).sum()
    mean = total / count
    return float(mean), float(np.sqrt(max(0.0, squares / count - mean**2)) or 1.0)


class DataPipeline(L.LightningDataModule):
    """Set the output schema, then load one archive or predefined splits."""

    def __init__(self, *, seed=42):
        super().__init__()
        self.seed = seed
        self._tasks = {}
        self.train_dataset = self.val_dataset = self.test_dataset = None

    @property
    def tasks(self):
        return MappingProxyType(self._tasks)

    @property
    def num_classes(self):
        """Class count for one head; use tasks[name].num_classes for multiple heads."""
        if len(self._tasks) != 1:
            raise ValueError("num_classes is only available for one head; use data.tasks for named heads.")
        return next(iter(self._tasks.values())).num_classes

    def set_classes(self, classes: int | Task | None = None, /, **heads: int | Task):
        """Use set_classes(3) or set_classes(category=5, target=7). Named heads keep order."""
        self._check_unloaded()
        if (classes is None) == (not heads):
            raise ValueError("Use set_classes(3) or set_classes(category=5, target=7).")
        specs = {"logits": classes} if classes is not None else heads
        if any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) or name == "spectrogram" for name in specs):
            raise ValueError("Head names must be identifiers starting with a letter, excluding 'spectrogram'.")
        self._tasks = {name: spec if isinstance(spec, Task) else Task(spec) for name, spec in specs.items()}
        return self

    def load_npz(
        self, path, *, features_key="X", labels_key=None, layout="conv", data_shape=None,
        batch_size=32, num_workers=0, test_size=0.15, val_size=0.15,
        augment_train=True, normalization=None, train_transform=None,
    ):
        """Load spectrograms; train_transform replaces built-in train augmentation."""
        self._check_unloaded(require_tasks=True)
        with np.load(path, allow_pickle=False) as archive:
            features = self._read_features(archive, features_key)
            labels = self._read_labels(archive, labels_key, "y")
        return self._load(features, labels, layout, data_shape or tuple(features.shape[1:]),
                          batch_size, num_workers, test_size, val_size, augment_train, normalization,
                          train_transform)

    def load_npz_splits(
        self, train_path, val_path, test_path, *, features_key="data", labels_key=None,
        names_key="names", layout="conv", data_shape=None, batch_size=32, num_workers=0,
        augment_train=True, normalization=None, train_transform=None,
    ):
        """Load predefined splits; train_transform replaces built-in train augmentation."""
        self._check_unloaded(require_tasks=True)
        if isinstance(names_key, str) and len(self._tasks) == 1:
            names_key = {next(iter(self._tasks)): names_key}
        if names_key is not None and (not isinstance(names_key, dict) or set(names_key) != set(self._tasks)):
            raise ValueError(f"names_key must map every head to an NPZ key: {tuple(self._tasks)} (or be None).")

        datasets = []
        class_names = {}
        train_shape = None
        for split, path in zip(("train", "val", "test"), (train_path, val_path, test_path)):
            with np.load(path, allow_pickle=False) as archive:
                features = self._read_features(archive, features_key)
                labels = self._read_labels(archive, labels_key, "labels")
                names = self._read_names(archive, names_key, split)
            if split == "train":
                train_shape = features.shape[1:]
            elif features.shape[1:] != train_shape:
                raise ValueError(f"{split} spectrogram shape must match train: {train_shape}.")
            self._check_lengths(features, labels)
            indices = np.arange(len(features))
            encoded = {}
            for name, spec in self._tasks.items():
                if split == "train":
                    encoded[name], class_names[name] = _encode(labels[name], spec, indices, name, names.get(name))
                else:
                    if names_key is not None and names[name] != class_names[name]:
                        raise ValueError(f"{split} class names and order for head '{name}' must match train.")
                    encoded[name], actual = _encode(labels[name], spec, indices, name, class_names[name])
                    if actual != class_names[name]:
                        raise ValueError(f"{split} cannot introduce class names not established by train for head '{name}'.")
            datasets.append((features, encoded, indices))
        shape = train_shape if data_shape is None else data_shape
        self._check_options(datasets[0][0], layout, shape, batch_size, num_workers)
        return self._set_datasets(datasets, class_names, layout, shape, batch_size, num_workers,
                                  augment_train, normalization, train_transform)

    def load_audio(
        self, path, *, paths_key="paths", labels_key=None, audio_dir=None, sample_rate=44100,
        layout="conv", data_shape=(256, 173), batch_size=32, num_workers=0,
        test_size=0.15, val_size=0.15, transform=None, normalization=None, trusted_manifest=False,
    ):
        """Read an NPZ manifest of audio paths and labels; compute mel features on CPU."""
        self._check_unloaded(require_tasks=True)
        with np.load(path, allow_pickle=trusted_manifest) as archive:
            paths = archive[paths_key]
            labels = self._read_labels(archive, labels_key, "y")
        if paths.ndim != 1:
            raise ValueError("Audio paths must be a one-dimensional array.")
        features = _RawMel(Path(audio_dir) if audio_dir is not None else Path(path).parent,
                           paths.astype(str), sample_rate, data_shape[0], transform)
        return self._load(features, labels, layout, data_shape, batch_size, num_workers,
                          test_size, val_size, transform is not None, normalization)

    def _check_unloaded(self, require_tasks=False):
        if self.train_dataset is not None:
            raise RuntimeError("Data is already loaded. Create a new environment to change the dataset or schema.")
        if require_tasks and not self._tasks:
            raise RuntimeError("Call data.set_classes(...) before loading data.")

    @staticmethod
    def _read_features(archive, key):
        features = archive[key]
        if features.ndim == 4 and features.shape[1] == 1:
            features = features[:, 0]
        if features.ndim != 3 or min(features.shape) == 0 or features.dtype.kind not in "iuf":
            raise ValueError("Spectrograms must be numeric with shape [N, mel, time] or [N, 1, mel, time].")
        return features

    def _read_names(self, archive, keys, split):
        names = {}
        for head, key in (keys or {}).items():
            if key not in archive:
                raise ValueError(f"{split} archive is missing class names key '{key}'.")
            values = archive[key]
            count = self._tasks[head].num_classes
            if values.shape != (count,) or values.dtype.kind not in "SU":
                raise ValueError(f"{split} head '{head}' needs {count} class names in a string array.")
            names[head] = tuple(values.astype(str).tolist())
            if "" in names[head] or len(set(names[head])) != count:
                raise ValueError(f"{split} head '{head}' needs nonempty, unique class names.")
        return names

    def _read_labels(self, archive, labels_key, default_key):
        if labels_key is None:
            labels_key = default_key if len(self._tasks) == 1 else dict(zip(self._tasks, self._tasks))
        if isinstance(labels_key, str) and len(self._tasks) == 1:
            labels_key = {next(iter(self._tasks)): labels_key}
        if not isinstance(labels_key, dict) or set(labels_key) != set(self._tasks):
            raise ValueError(f"labels_key must map every head to an NPZ key: {tuple(self._tasks)}.")
        return {name: archive[labels_key[name]] for name in self._tasks}

    @staticmethod
    def _check_options(features, layout, shape, batch_size, num_workers):
        if layout not in ("conv", "sequence", "mel"):
            raise ValueError("layout must be 'conv', 'sequence', or 'mel'.")
        if len(shape) != 2 or min(shape) <= 0 or (isinstance(features, np.ndarray) and shape[0] != features.shape[1]):
            raise ValueError("data_shape must be (n_mels, time), matching the archive's mel dimension.")
        if batch_size < 1 or num_workers < 0:
            raise ValueError("batch_size must be positive and num_workers nonnegative.")

    @staticmethod
    def _check_lengths(features, labels):
        n = len(features)
        if n == 0 or any(v.ndim == 0 or len(v) != n for v in labels.values()):
            raise ValueError("Features and labels must have the same nonzero number of examples.")

    def _load(self, features, labels, layout, shape, batch_size, num_workers,
              test_size, val_size, augment_train, normalization, train_transform=None):
        self._check_options(features, layout, shape, batch_size, num_workers)
        self._check_lengths(features, labels)
        indices = np.arange(len(features))
        strata = None
        if len(self._tasks) == 1:
            name, task = next(iter(self._tasks.items()))
            if task.kind == "multiclass":
                values = labels[name]
                strata = values.argmax(axis=1) if values.ndim == 2 and values.shape[1] > 1 else values.reshape(-1)
        # val_size is a fraction of the examples remaining after the test split.
        train_val, test = train_test_split(indices, test_size=test_size, random_state=self.seed, stratify=strata)
        train, val = train_test_split(train_val, test_size=val_size, random_state=self.seed,
                                      stratify=None if strata is None else strata[train_val])
        encoded, class_names = {}, {}
        for name, spec in self._tasks.items():
            encoded[name], class_names[name] = _encode(labels[name], spec, train, name)
        datasets = [(features, encoded, indices) for indices in (train, val, test)]
        return self._set_datasets(datasets, class_names, layout, shape, batch_size, num_workers,
                                  augment_train, normalization, train_transform)

    def _set_datasets(self, datasets, class_names, layout, shape, batch_size, num_workers,
                      augment_train, normalization, train_transform=None):
        if train_transform is not None and not callable(train_transform):
            raise TypeError("train_transform must be callable or None.")
        if normalization is None:
            train_features, _, train = datasets[0]
            normalization = _train_stats(train_features, train, shape[1])
        mean, std = normalization
        if not np.isfinite([mean, std]).all() or std <= 0:
            raise ValueError("normalization must be a finite (mean, std) with std > 0.")
        self.normalization = (float(mean), float(std))
        self.class_names = class_names
        self.batch_size, self.num_workers = batch_size, num_workers
        self.train_dataset, self.val_dataset, self.test_dataset = (
            _Samples(features, labels, indices, shape, layout, self.normalization,
                     augment_train if i == 0 else False, train_transform if i == 0 else None)
            for i, (features, labels, indices) in enumerate(datasets)
        )
        return self

    def _loader(self, dataset, shuffle=False):
        if dataset is None:
            raise RuntimeError("Call data.load_npz(...), data.load_npz_splits(...), or data.load_audio(...) first.")
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, num_workers=self.num_workers,
                          persistent_workers=self.num_workers > 0, pin_memory=torch.cuda.is_available())

    def train_dataloader(self):
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val_dataset)

    def test_dataloader(self):
        return self._loader(self.test_dataset)
