"""Output contract shared by data, training, and export."""

from dataclasses import dataclass
from typing import Literal

import torch


@dataclass(frozen=True)
class Task:
    """One classification head. Multilabel heads accept multi-hot targets."""

    num_classes: int
    kind: Literal["multiclass", "multilabel"] = "multiclass"

    def __post_init__(self):
        if type(self.num_classes) is not int or self.num_classes < (1 if self.kind == "multilabel" else 2):
            raise ValueError("A multiclass head needs at least 2 classes; a multilabel head at least 1.")
        if self.kind not in ("multiclass", "multilabel"):
            raise ValueError("Task.kind must be 'multiclass' or 'multilabel'.")


def ordered_outputs(value, names):
    if isinstance(value, dict):
        if set(value) != set(names):
            raise ValueError(f"Expected model output keys {names}, got {tuple(value)}.")
        return tuple(value[name] for name in names)
    if isinstance(value, (tuple, list)) and len(value) == len(names):
        return tuple(value)
    if isinstance(value, torch.Tensor) and len(names) == 1:
        return (value,)
    raise ValueError(f"Expected {len(names)} model output(s) in order {names}.")


def checked_outputs(value, tasks, batch_size):
    outputs = ordered_outputs(value, tuple(tasks))
    for (name, task), logits in zip(tasks.items(), outputs):
        expected = (batch_size, task.num_classes)
        if not isinstance(logits, torch.Tensor) or logits.shape != expected or not logits.is_floating_point():
            raise ValueError(f"Model output '{name}' must be floating-point logits of shape {expected}; "
                             f"got shape {getattr(logits, 'shape', None)} and dtype {getattr(logits, 'dtype', None)}.")
    return outputs
