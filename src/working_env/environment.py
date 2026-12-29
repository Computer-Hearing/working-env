"""Discoverable entry point for audio classification experiments."""

from inspect import signature
from pathlib import Path

import lightning as L

from .data import DataPipeline
from .export import ModelExport
from .training import Run, Training


class AudioEnvironment:
    """Set up data, train a PyTorch model, and export an experiment's best weights."""

    def __init__(self, name="audio", *, seed=42, root_dir=".", use_mlflow=False):
        L.seed_everything(seed, workers=True)
        self.data = DataPipeline(seed=seed)
        self.export = ModelExport()
        self.training = Training(self.data, name=name, root_dir=Path(root_dir).resolve(),
                                 use_mlflow=use_mlflow, exporter=self.export)

    def help(self, topic=None):
        """Show a quickstart or signatures and examples for data, training, export, or run."""
        topics = {
            "data": ("env.data", (self.data.set_classes, self.data.load_npz, self.data.load_npz_splits,
                                  self.data.load_audio),
                     "set_classes(3) or set_classes(category=5, target=7).\n"
                     "For multi-hot labels use Task(n, 'multilabel'). For named heads, pass\n"
                     "labels_key={'category': 'array2', 'target': 'array3'} when keys differ.\n"
                     "Layouts: conv [B,1,mel,time], sequence [B,time,mel], mel [B,mel,time]."),
            "training": ("env.training", (self.training.fit,),
                         "Pass an nn.Module returning raw logits [B, classes] for each head.\n"
                         "For several heads, return a tuple in set_classes order or a dict by name."),
            "export": ("env.export", (self.export.save,),
                       "For trained models prefer run.export_best(...) to use the best checkpoint."),
            "run": ("run", (Run.plot_history, Run.test_best, Run.predict_best, Run.export_best),
                    "run.best_checkpoint is the checkpoint path; run.log_dir contains CSV logs by default."),
        }
        if topic is None:
            print("AudioEnvironment quickstart\n"
                  "  env.data.set_classes(3)\n"
                  "  env.data.load_npz('mel_dataset.npz', layout='sequence')\n"
                  "  run = env.training.fit(model, max_epochs=10)\n"
                  "  run.test_best()\n"
                  "  run.export_best('artefacts', name='my_model')\n\n"
                  "More: env.help('data'), env.help('training'), env.help('export'), env.help('run')")
            return
        if topic not in topics:
            raise ValueError(f"Unknown help topic {topic!r}. Choose from {', '.join(topics)}.")
        prefix, methods, details = topics[topic]
        for method in methods:
            sig = signature(method)
            parameters = [p for p in sig.parameters.values() if p.name != "self"]
            print(f"{prefix}.{method.__name__}{sig.replace(parameters=parameters)}")
            print(f"  {method.__doc__}")
        print(details)
