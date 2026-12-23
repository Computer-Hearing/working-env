"""Export PyTorch weights alongside a Triton-ready ONNX model repository."""

import re
from pathlib import Path

import torch
from torch import nn

from .tasks import ordered_outputs


class _OnnxOutputs(nn.Module):
    def __init__(self, model, output_names):
        super().__init__()
        self.model, self.output_names = model, output_names

    def forward(self, x):
        return ordered_outputs(self.model(x), self.output_names)


class ModelExport:
    def save(self, model: nn.Module, example: torch.Tensor, directory="artefacts", *,
             name, output_names=("logits",), max_batch_size=32):
        """Export an eval model with one spectrogram input and ordered logits outputs."""
        from .saver import ModelSaver

        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name):
            raise ValueError("Use a model name containing only letters, digits, underscores, dots or hyphens.")
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be positive for batched export.")
        root = Path(directory)
        triton = root / "triton" / name
        paths = {"weights": root / f"{name}.pth", "onnx": triton / "1" / "model.onnx",
                 "triton_config": triton / "config.pbtxt"}
        # Export on the model's current device; the run helper supplies an isolated CPU copy.
        ref = next(model.parameters(), next(model.buffers(), example))
        example = example.to(ref.device)
        modes = [(module, module.training) for module in model.modules()]
        try:
            ModelSaver(_OnnxOutputs(model, tuple(output_names)), device=ref.device).export_onnx(
                str(paths["onnx"]), example, input_names=["spectrogram"], output_names=list(output_names),
            )
            saver = ModelSaver(model, device=ref.device)
            saver.generate_triton_pbtxt(str(paths["onnx"]), str(paths["triton_config"]), name, max_batch_size)
            saver.save_weights(str(paths["weights"]))
        finally:
            for module, was_training in modes:
                module.training = was_training
        return paths
