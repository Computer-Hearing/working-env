# Модель и обучение

## Подберите модель под `layout`

Фреймворк принимает обычный `torch.nn.Module`. На вход поступает тензор из загрузчика, на выходе ожидаются сырые логиты `[B, C]`. Не добавляйте `softmax` или `sigmoid`: функции потерь уже учитывают их. Не убирайте ось батча через `squeeze()` без указания размерности — это ломает случай `B=1`.

Для `layout="conv"` подойдёт CNN из [быстрого старта](01-start.md). Для `layout="sequence"` можно использовать LSTM:

```python
from torch import nn


class AudioLSTM(nn.Module):
    def __init__(self, n_mels, num_classes):
        super().__init__()
        self.rnn = nn.LSTM(n_mels, 64, batch_first=True)
        self.head = nn.Linear(64, num_classes)

    def forward(self, x):
        sequence, _ = self.rnn(x)
        return self.head(sequence.mean(dim=1))


x, _ = next(iter(data.val_dataloader()))  # data загружена с layout="sequence"
model = AudioLSTM(n_mels=x.shape[-1], num_classes=data.num_classes)
```

## Несколько голов и multilabel

Пример для NPZ с `X`, `y_category` (`[N]` или one-hot `[N,5]`) и `y_tags` (multi-hot `[N,3]`):

```python
from torch import nn

from src.working_env import AudioEnvironment, Task


env = AudioEnvironment("category_and_tags", seed=42)
data = env.data.set_classes(category=5, tags=Task(3, "multilabel")).load_npz(
    "spectrograms.npz", labels_key={"category": "y_category", "tags": "y_tags"},
    layout="mel",
)


class TwoHeads(nn.Module):
    def __init__(self, n_mels):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_mels, 64), nn.ReLU())
        self.category = nn.Linear(64, 5)
        self.tags = nn.Linear(64, 3)

    def forward(self, x):
        features = self.encoder(x.mean(dim=-1))
        return {"category": self.category(features), "tags": self.tags(features)}


x, _ = next(iter(data.val_dataloader()))
run = env.training.fit(TwoHeads(n_mels=x.shape[1]), monitor="val_category_f1", max_epochs=20)
```

Модель может вернуть словарь с точными именами голов или кортеж в порядке `set_classes(...)`. Multiclass использует `CrossEntropyLoss`, multilabel — `BCEWithLogitsLoss`. Для нескольких голов потери суммируются; `val_f1` усредняет F1 голов. `data.num_classes` работает только для одной головы; для нескольких используйте `data.tasks["category"].num_classes`.

## Параметры `fit()`

```python
import torch

run = env.training.fit(
    model,
    max_epochs=30,
    monitor="val_f1", mode="max", patience=8,
    optimizer=torch.optim.AdamW, lr=3e-4, weight_decay=1e-2,
    optimizer_kwargs={"betas": (0.9, 0.99)},
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau,
    scheduler_kwargs={"factor": 0.5, "patience": 3},
    scheduler_monitor="val_loss",
    accelerator="auto", devices=1,
    gradient_clip_val=1.0, log_every_n_steps=10,
)
```

- По умолчанию: `Adam`, `lr=1e-3`, `weight_decay=0`, без scheduler. Если `mode` не задан, метрики, оканчивающиеся на `loss`, минимизируются, остальные максимизируются.
- `monitor` выбирает лучший чекпойнт и управляет ранней остановкой. `patience` считается в проверках валидации. Для задач с несколькими головами доступны, например, `val_category_f1` и `val_tags_f1`.
- `criterion=...` переопределяет loss только для одной головы. Используйте подходящую функцию: multiclass получает целочисленные ID, multilabel — вещественную multi-hot матрицу.
- Дополнительные параметры передаются Lightning `Trainer`. `callbacks`, `logger`, `enable_checkpointing` и `fast_dev_run` зарезервированы. Для тестового запуска используйте `max_epochs=1` и при необходимости `limit_train_batches` / `limit_val_batches`.
- Для CPU задайте `accelerator="cpu", devices=1`; для доступного CUDA GPU — `accelerator="gpu", devices=1`. Для повторяемости фиксируйте `seed`, параметры модели и выборки; один seed не измеряет разброс обучения.

## Логи и чекпойнты

`AudioEnvironment(..., root_dir="experiment_outputs")` складывает запуски в отдельные подпапки под `logs/` и `checkpoints/`. Сохраните `run.best_checkpoint` и `run.log_dir` после обучения. `test_best()`, `predict_best()` и `export_best()` используют лучший чекпойнт, а не текущие веса `model`.

По умолчанию используется CSV. Для MLflow задайте `env_config.mlflow_tracking_uri` и создайте `AudioEnvironment(..., use_mlflow=True)`:

```python
from src.working_env import AudioEnvironment, env_config

env_config.mlflow_tracking_uri = "file:./mlruns"
env = AudioEnvironment("experiment_mlflow", use_mlflow=True)
```

`run.plot_history()` требует CSV и не читает MLflow. Текущий `fit()` не предоставляет отдельный интерфейс для полноценного возобновления обучения из `.ckpt` с состоянием оптимизатора; для такого сценария нужен отдельный запуск через Lightning или расширение фреймворка. Для дообучения с новым оптимизатором можно загрузить экспортированные `.pth` в ту же архитектуру и вызвать `fit()` заново.
