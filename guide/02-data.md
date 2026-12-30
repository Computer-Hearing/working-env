# Данные и разметка

Сначала вызовите `set_classes(...)`, затем один из трёх загрузчиков. Чтобы переключиться на другой датасет или изменить схему, создайте новый `AudioEnvironment`.

## Схема задач

| Задача | Вызов | Метки в архиве | Выход сети |
| --- | --- | --- | --- |
| Один из `C` классов | `set_classes(C)` | ID `0..C-1`, one-hot `[N,C]` либо имена | Логиты `[B,C]` |
| Несколько голов | `set_classes(category=5, action=7)` | Отдельный массив для каждой головы | Кортеж в порядке объявления или словарь по именам голов |
| Несколько меток на клип | `set_classes(tags=Task(3, "multilabel"))` | Бинарный multi-hot `[N,3]` | Логиты `[B,3]` |
| Смешанные головы | `set_classes(category=5, tags=Task(3, "multilabel"))` | Массивы по типу каждой головы | Словарь или кортеж логитов |

`Task` импортируется из `src.working_env`. Для одной неназванной головы внутреннее имя — `logits`. Для строковых меток без отдельного массива имён порядок определяется по отсортированным именам из train. Сохраняйте строки как Unicode-массив, а не `dtype=object`. Массив `names` для one-hot должен идти в порядке столбцов, а не в произвольном порядке.

## Один NPZ: фреймворк делит данные сам

```python
from src.working_env import AudioEnvironment

env = AudioEnvironment("road_surface", seed=42)
data = env.data.set_classes(3).load_npz(
    "mel_dataset.npz", features_key="X", labels_key="y",
    layout="sequence", test_size=0.15, val_size=0.15,
)
```

`test_size` применяется ко всему набору, `val_size` — к оставшимся после отделения test примерам. В примере доля val около 12,75%, а не 15%. Для одной multiclass-головы разбиение стратифицировано. Для связанных клипов (например, окон из одной записи) заранее разделите исходные записи и используйте следующий сценарий: автоматическое разбиение не учитывает группы.

## Три готовых NPZ: без переразбиения

```python
from pathlib import Path

import numpy as np

from src.working_env import AudioEnvironment

root = Path("path/to/transport_logmel_npz")
with np.load(root / "train.npz", allow_pickle=False) as archive:
    n_classes = len(archive["names"])

env = AudioEnvironment("transport", seed=42, root_dir="experiment_outputs")
data = env.data.set_classes(n_classes).load_npz_splits(
    root / "train.npz", root / "val.npz", root / "test.npz",
    layout="conv", batch_size=32, num_workers=0,
)
print(data.class_names["logits"])
```

По умолчанию ключи — `data`, `labels`, `names`. Для one-hot матрицы `labels.argmax(axis=1)` возвращает индексы всех примеров, а `names[labels.argmax(axis=1)]` — их имена. Для датасета без `nothing` достаточно сменить папку: число классов берётся из train. Во всех трёх архивах должны совпасть размеры спектрограммы и порядок `names`. Архивы загружаются в память.

- Другие имена ключей: `features_key="X", labels_key="y", names_key="class_names"`.
- Если архивация не хранит имён, используйте `names_key=None`. Для числовых меток тогда храните соответствие ID ↔ класс самостоятельно.
- Для нескольких голов, например `category` и `tags`, передайте `labels_key={"category": "y_category", "tags": "y_tags"}` и `names_key={"category": "categories", "tags": "tag_names"}` или `names_key=None`. Если не задать `labels_key`, для нескольких голов ключи берутся из их имён.

Пример создания одного архива для любой выборки из уже рассчитанных спектрограмм:

```python
import numpy as np

# specs: [N, mel, time], ids: [N], class_names: список в порядке ID.
def save_split(path, specs, ids, class_names):
    names = np.asarray(class_names, dtype=str)
    labels = np.eye(len(names), dtype=np.uint8)[ids]
    np.savez(path, data=np.asarray(specs, dtype=np.float32), labels=labels, names=names)
```

## WAV: расчёт признаков внутри загрузчика

`load_audio` принимает **NPZ-манифест**, а не папку с WAV. Он читает аудио на CPU и делит примеры сам. Пример с CSV `clips.csv`, где есть столбцы `path` (относительно `wav/`) и `label` (имя класса):

```python
from pathlib import Path

import numpy as np
import pandas as pd

from src.working_env import AudioEnvironment

root = Path("path/to/dataset")
clips = pd.read_csv(root / "clips.csv", dtype=str)
np.savez(root / "manifest.npz", paths=clips["path"].to_numpy(dtype=str),
         y=clips["label"].to_numpy(dtype=str))
env = AudioEnvironment("wav", seed=42)
data = env.data.set_classes(clips["label"].nunique()).load_audio(
    root / "manifest.npz", audio_dir=root / "wav",
    sample_rate=44_100, data_shape=(128, 173), layout="conv",
)
```

Без `audio_dir` относительные пути считаются от каталога манифеста. Ключ путей можно изменить через `paths_key`, меток — через `labels_key`. Не включайте `trusted_manifest=True` для файлов неизвестного происхождения: он разрешает загрузку pickle. Используйте обычные Unicode-массивы для путей, чтобы обходиться без этого флага.

Этот загрузчик использует `librosa` для чтения/ресемплинга и `torchaudio` для mel и dB (`n_fft=2048`, `hop_length=512`, `f_max=min(16384, sr/2)`, `top_db=80`). Он **не воспроизводит** произвольный рецепт, которым уже мог быть создан ваш NPZ. Если нужны готовые WAV-сплиты или свои параметры mel, сначала рассчитайте признаки отдельно, затем вызовите `load_npz_splits`.

## Выбор `layout` и проверка входа

| `layout` | Вход модели | Пример для mel = 128, time = 173 |
| --- | --- | --- |
| `conv` | `[B, 1, mel, time]` | `[B, 1, 128, 173]` |
| `sequence` | `[B, time, mel]` | `[B, 173, 128]` |
| `mel` | `[B, mel, time]` | `[B, 128, 173]` |

NPZ принимает `[N, mel, time]` и `[N, 1, mel, time]`. `data_shape=(n_mels, time)` не пересчитывает mel: число полос для NPZ должно совпасть с исходным, а время обрезается справа или дополняется справа нулями **после нормализации**. Для трёх NPZ исходная форма должна совпадать между выборками даже при заданном `data_shape`.

```python
x, targets = next(iter(data.val_dataloader()))
print(x.shape, x.dtype)
print({name: (t.shape, t.dtype) for name, t in targets.items()})
print([len(d) for d in (data.train_dataset, data.val_dataset, data.test_dataset)])
```

Train перемешивается при чтении батчей, val и test — нет. Подробнее: [нормализация и аугментация](03-transforms.md).
