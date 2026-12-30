# Быстрый старт

## Установка

Из терминала:

```bash
git clone --branch refactoring_2 --single-branch https://github.com/Computer-Hearing/working-env.git
cd working-env
python -m pip install -r src/requirements.txt
```

В Colab — в отдельных ячейках, если клона ещё нет:

```ipython
!git clone --branch refactoring_2 --single-branch https://github.com/Computer-Hearing/working-env.git
%cd working-env
%pip install -r src/requirements.txt
```

Если репозиторий уже клонирован, обновите его через `git pull` вместо повторного клонирования. Если Python уже импортировал старую версию модулей, перезапустите ядро. Для обучения на GPU выберите GPU в настройках среды Colab; для локальной установки убедитесь, что сборки `torch` и `torchaudio` совместимы между собой и с нужным устройством.

## Полный пробный запуск на CPU

Пример создаёт числовые признаки, не скачивает датасет и обучает маленькую модель одну эпоху. Запускается целиком из корня репозитория.

```python
from pathlib import Path

import numpy as np
from torch import nn

from src.working_env import AudioEnvironment

root = Path("quickstart_output")
root.mkdir(exist_ok=True)
rng = np.random.default_rng(42)
y = np.repeat(np.arange(3), 24)
x = rng.normal(size=(len(y), 16, 24)).astype(np.float32)
for i in range(3):
    x[y == i, i * 4:(i + 1) * 4, :] += 2.0
np.savez(root / "toy.npz", X=x, y=y)

env = AudioEnvironment("quickstart", seed=42, root_dir=root)
data = env.data.set_classes(3).load_npz(
    root / "toy.npz", layout="conv", batch_size=16, augment_train=False,
)
model = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d((4, 1)),
    nn.Flatten(),
    nn.Linear(8 * 4, data.num_classes),
)
run = env.training.fit(model, max_epochs=1, accelerator="cpu", devices=1)
run.plot_history()
print(run.test_best())
print("Лучший чекпойнт:", run.best_checkpoint)
```

## Переход на свой датасет

1. Подготовьте архивы или WAV-манифест по [главе о данных](02-data.md). В Colab сперва скачайте и распакуйте их собственным способом, затем укажите абсолютный путь к данным, например `/content/dataset/`. После `%cd working-env` относительные пути отсчитываются от репозитория.
2. Проверьте форму входа и подберите `layout` под [свою модель](04-training.md). Загрузка данных не меняет архитектуру сети.
3. После обучения проверьте [качество на тесте](05-evaluation.md), затем [экспортируйте и скачайте артефакты](06-export.md).
