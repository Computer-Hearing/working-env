"""Train a plain nn.Module against the data pipeline's output contract."""

from copy import deepcopy
from pathlib import Path

import lightning as L
import torch
from torch import nn
from torchmetrics.classification import (
    BinaryAccuracy, BinaryF1Score, MulticlassAccuracy, MulticlassF1Score,
    MultilabelAccuracy, MultilabelF1Score,
)

from .runner import Runner
from .tasks import checked_outputs


class _Classifier(L.LightningModule):
    def __init__(self, model, tasks, *, lr, weight_decay, criterion, optimizer, scheduler,
                 optimizer_kwargs, scheduler_kwargs, scheduler_monitor):
        super().__init__()
        self.model = model
        self.tasks = dict(tasks)
        self.lr, self.weight_decay = lr, weight_decay
        self.optimizer, self.scheduler = optimizer, scheduler
        self.optimizer_kwargs, self.scheduler_kwargs = optimizer_kwargs or {}, scheduler_kwargs or {}
        self.scheduler_monitor = scheduler_monitor
        self.custom_loss = criterion
        self.losses = nn.ModuleList(nn.CrossEntropyLoss() if spec.kind == "multiclass"
                                    else nn.BCEWithLogitsLoss() for spec in tasks.values())
        for stage in ("train", "val", "test"):
            pairs = []
            for spec in tasks.values():
                n = spec.num_classes
                if spec.kind == "multiclass":
                    pairs.append(nn.ModuleList([MulticlassAccuracy(n, average="micro"), MulticlassF1Score(n)]))
                elif n == 1:
                    pairs.append(nn.ModuleList([BinaryAccuracy(), BinaryF1Score()]))
                else:
                    pairs.append(nn.ModuleList([MultilabelAccuracy(n, average="micro"), MultilabelF1Score(n)]))
            setattr(self, f"{stage}_metrics", nn.ModuleList(pairs))

    def forward(self, x):
        return self.model(x)

    def _step(self, batch, stage):
        x, labels = batch
        outputs = checked_outputs(self(x), self.tasks, len(x))
        losses = []
        for i, (name, spec) in enumerate(self.tasks.items()):
            logits, y = outputs[i], labels[name]
            criterion = self.custom_loss if self.custom_loss is not None else self.losses[i]
            losses.append(criterion(logits, y))
            prediction = logits.argmax(1) if spec.kind == "multiclass" else (logits >= 0).long()
            for metric, value in zip(getattr(self, f"{stage}_metrics")[i], ("acc", "f1")):
                metric.update(prediction, y.long())
                if len(self.tasks) > 1:
                    self.log(f"{stage}_{name}_{value}", metric, on_step=False, on_epoch=True)
        loss = torch.stack(losses).sum()
        self.log(f"{stage}_loss", loss, batch_size=len(x), on_step=False, on_epoch=True)
        return loss

    def _end_epoch(self, stage):
        pairs = getattr(self, f"{stage}_metrics")
        for j, value in enumerate(("acc", "f1")):
            mean = torch.stack([pair[j].compute() for pair in pairs]).mean()
            self.log(f"{stage}_{value}", mean, prog_bar=value == "f1" and stage == "val")
        # Logged Metric objects are reset by Lightning after the hook. Single-head
        # metrics are only logged as scalars, so reset them explicitly.
        if len(pairs) == 1:
            for metric in pairs[0]:
                metric.reset()

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._step(batch, "test")

    def on_train_epoch_end(self):
        self._end_epoch("train")

    def on_validation_epoch_end(self):
        self._end_epoch("val")

    def on_test_epoch_end(self):
        self._end_epoch("test")

    def predict_step(self, batch, batch_idx):
        x, labels = batch
        outputs = checked_outputs(self(x), self.tasks, len(x))
        return {name: {"pred": (logits.argmax(1) if spec.kind == "multiclass" else (logits >= 0).long()).cpu(),
                       "true": labels[name].cpu()}
                for (name, spec), logits in zip(self.tasks.items(), outputs)}

    def configure_optimizers(self):
        options = {"lr": self.lr, "weight_decay": self.weight_decay, **self.optimizer_kwargs}
        optimizer = self.optimizer(self.parameters(), **options)
        if self.scheduler is None:
            return optimizer
        scheduler = self.scheduler(optimizer, **self.scheduler_kwargs)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": self.scheduler_monitor}}


class Training:
    def __init__(self, data, *, name, root_dir, use_mlflow, exporter):
        self.data = data
        self.name, self.root_dir, self.use_mlflow = name, root_dir, use_mlflow
        self._exporter = exporter

    def fit(self, model: nn.Module, *, max_epochs=10, monitor="val_f1", mode=None, patience=10,
            lr=1e-3, weight_decay=0.0, criterion=None, optimizer=torch.optim.Adam, optimizer_kwargs=None,
            scheduler=None, scheduler_kwargs=None, scheduler_monitor="val_loss", **trainer_kwargs):
        """Check a real batch, fit the model, and return a Run tied to its best checkpoint."""
        if self.data.train_dataset is None:
            raise RuntimeError("Load data before training: env.data.load_npz(...) or env.data.load_audio(...).")
        reserved = {"callbacks", "logger", "enable_checkpointing", "fast_dev_run"} & trainer_kwargs.keys()
        if reserved:
            raise ValueError(f"These Trainer options are managed by the environment: {sorted(reserved)}.")
        if criterion is not None and len(self.data.tasks) != 1:
            raise ValueError("A custom criterion is supported for one head; multiple heads use their default losses.")
        x, _ = next(iter(self.data.val_dataloader()))
        modes = [(module, module.training) for module in model.modules()]
        ref = next(model.parameters(), next(model.buffers(), x))
        try:
            model.eval()
            with torch.no_grad():
                checked_outputs(model(x.to(ref.device)), self.data.tasks, len(x))
        finally:
            for module, was_training in modes:
                module.training = was_training
        module = _Classifier(model, self.data.tasks, lr=lr, weight_decay=weight_decay, criterion=criterion,
                             optimizer=optimizer, optimizer_kwargs=optimizer_kwargs, scheduler=scheduler,
                             scheduler_kwargs=scheduler_kwargs, scheduler_monitor=scheduler_monitor)
        runner = Runner(experiment_name=self.name, use_mlflow=self.use_mlflow, root_dir=self.root_dir)
        trainer = runner.get_trainer(max_epochs=max_epochs, monitor=monitor, patience=patience,
                                     mode=mode or ("min" if monitor.endswith("loss") else "max"), **trainer_kwargs)
        trainer.fit(module, datamodule=self.data)
        best = trainer.checkpoint_callback.best_model_path
        if not best:
            raise RuntimeError(f"No best checkpoint was written. Check that '{monitor}' is logged during validation.")
        return Run(trainer, module, self.data, Path(best).resolve(), x[:1].clone(), self._exporter)


class Run:
    """One training run. Evaluation and export always use its best checkpoint."""

    def __init__(self, trainer, module, data, best_path, example, exporter):
        self.trainer, self.best_checkpoint = trainer, best_path
        self._module, self._data, self._example, self._exporter = module, data, example, exporter

    @property
    def log_dir(self):
        """Directory containing metrics.csv for the default CSV logger."""
        return self.trainer.log_dir

    def plot_history(self, *, show=True):
        """Plot train and validation loss, accuracy, and F1 from CSV logs; return the figure."""
        path = Path(self.log_dir) / "metrics.csv" if self.log_dir else None
        if path is None or not path.is_file():
            raise FileNotFoundError("plot_history requires metrics.csv from the default CSV logger.")

        import matplotlib.pyplot as plt
        import pandas as pd

        history = pd.read_csv(path)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
        for ax, (metric, title) in zip(axes, (("loss", "Loss"), ("acc", "Accuracy"), ("f1", "F1"))):
            for split in ("train", "val"):
                column = f"{split}_{metric}"
                if column not in history:
                    continue
                rows = history[["epoch", column]].dropna().sort_values("epoch")
                if not rows.empty:
                    ax.plot(rows["epoch"] + 1, rows[column], marker=".", label=split)
            ax.set(title=title, xlabel="Epoch")
            ax.grid(alpha=0.25)
            if ax.lines:
                ax.legend()
        fig.tight_layout()
        if show:
            plt.show()
        return fig

    def test_best(self):
        """Return a dict of metrics on the held-out test split."""
        return self.trainer.test(self._module, datamodule=self._data,
                                 ckpt_path=str(self.best_checkpoint), verbose=False)[0]

    def predict_best(self):
        """Return {head: {'pred': tensor, 'true': tensor}} on the held-out test split."""
        batches = self.trainer.predict(self._module, dataloaders=self._data.test_dataloader(),
                                       ckpt_path=str(self.best_checkpoint))
        return {name: {key: torch.cat([batch[name][key] for batch in batches]) for key in ("pred", "true")}
                for name in self._data.tasks}

    def export_best(self, directory="artefacts", *, name, max_batch_size=32):
        """Write best weights, a batched ONNX model, and a Triton configuration."""
        checkpoint = torch.load(self.best_checkpoint, map_location="cpu", weights_only=True)
        model = deepcopy(self._module.model).cpu()
        model.load_state_dict({k.removeprefix("model."): v for k, v in checkpoint["state_dict"].items()
                               if k.startswith("model.")})
        return self._exporter.save(model, self._example, directory, name=name,
                                   output_names=tuple(self._data.tasks), max_batch_size=max_batch_size)
