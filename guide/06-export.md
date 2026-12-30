# Экспорт, инференс и скачивание

## Экспорт лучшего чекпойнта

```python
paths = run.export_best("artifacts", name="transport_model", max_batch_size=32)
for key, path in paths.items():
    print(key, path)
```

Сигнатура: `export_best(directory="artefacts", *, name, max_batch_size=32)`.

| Ключ | Файл для примера выше | Назначение |
| --- | --- | --- |
| `weights` | `artifacts/transport_model.pth` | Веса `state_dict`, без архитектуры |
| `onnx` | `artifacts/triton/transport_model/1/model.onnx` | Модель для ONNX Runtime или Triton |
| `triton_config` | `artifacts/triton/transport_model/config.pbtxt` | Конфигурация Triton |

`name` задаёт имя `.pth` и папки модели Triton, а не имя `model.onnx`. Для отдельного ONNX с другим именем скопируйте файл и оставьте оригинал на месте для Triton:

```python
from pathlib import Path
from shutil import copy2

copy2(paths["onnx"], Path("artifacts") / "transport_model.onnx")
```

Если модель уже загружена в память и объекта `Run` нет, используйте `env.export.save(model, example, "artifacts", name="transport_model")`. `example` — подготовленный батч с правильным `layout`; при нескольких головах передайте `output_names=tuple(data.tasks)`. Этот способ экспортирует **текущие** веса, он не ищет лучший чекпойнт.

## Восстановление PyTorch и сохранение препроцессинга

```python
import torch

# Та же архитектура, что использовалась для обучения.
model = TransportModel(num_classes=data.num_classes)
model.load_state_dict(torch.load(paths["weights"], map_location="cpu", weights_only=True))
model.eval()
```

ONNX принимает **готовые нормализованные спектрограммы**, не WAV. Веса и ONNX не содержат правила препроцессинга или соответствие ID ↔ класс. Сохраните параметры WAV → mel, `(mean, std)`, порядок классов и форму входа рядом с моделью. Например, для одной или нескольких голов:

```python
import json
from pathlib import Path

# LAYOUT — значение, переданное загрузчику.
x, _ = next(iter(data.val_dataloader()))
metadata = {
    "layout": LAYOUT,
    "input_shape_without_batch": list(x.shape[1:]),
    "normalization": dict(zip(("mean", "std"), data.normalization)),
    "heads": {
        name: {"kind": task.kind, "num_classes": task.num_classes,
               "class_names": data.class_names[name]}
        for name, task in data.tasks.items()
    },
}
meta_path = Path(paths["weights"]).with_suffix(".json")
meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
```

Если `class_names` равно `null`, допишите соответствие самостоятельно. При наличии `spec_kwargs.json` или другого файла с параметрами расчёта спектрограмм положите его в артефакты. Сохраните также частоту дискретизации, правила приведения к моно, длительность и способ обрезки/дополнения. На инференсе повторите этот рецепт, а не вычисляйте среднее и стандартное отклонение заново.

## ONNX Runtime и переменный батч

Ось 0 у `spectrogram` и всех выходов динамическая по умолчанию. Остальные размерности соответствуют примеру экспорта. `max_batch_size` управляет конфигурацией Triton, не ограничивает ось батча в ONNX. Проверьте несколько размеров именно на своей архитектуре, например 1 и 3:

```python
import onnxruntime as ort

session = ort.InferenceSession(str(paths["onnx"]), providers=["CPUExecutionProvider"])
x, _ = next(iter(data.val_dataloader()))  # Для проверки нужен батч хотя бы из 3 примеров.
for size in (1, 3):
    batch = x[:size].cpu().numpy()
    logits = session.run(["logits"], {"spectrogram": batch})[0]
    assert logits.shape == (size, data.num_classes)
    print("Форма входа:", batch.shape, "ID классов:", logits.argmax(axis=1))
```

Пример рассчитан на стандартную multiclass-голову `logits`; для именованных голов используйте их имена. Для multiclass берите `argmax`, для multilabel стандартный порог применяется к логитам: `logits >= 0`. Если нужен `softmax` для multiclass или `sigmoid` для multilabel, вычислите его вне модели.

## Triton: динамическое объединение запросов

Указывайте `artifacts/triton` как корень репозитория моделей. Переменный размер входного батча ONNX и динамическое объединение отдельных запросов в Triton — разные вещи. Второе не включается автоматически. Чтобы включить его для stateless-модели, добавьте в `config.pbtxt` после экспорта:

```protobuf
dynamic_batching {
  max_queue_delay_microseconds: 1000
}
```

Положительный `max_batch_size` остаётся верхней границей батча. Задержка 1000 мкс — дополнительное ожидание ради набора батча, не гарантия общей задержки. Можно начать с `dynamic_batching {}` без дополнительного ожидания и измерить пропускную способность. Для ONNX Runtime без Triton формируйте батч в приложении самостоятельно.

## ZIP и скачивание из Colab

```python
from pathlib import Path
from shutil import copy2, make_archive

from google.colab import files

folder = Path("artifacts").resolve()
# Необязательно: включить исходный Lightning-чекпойнт.
copy2(run.best_checkpoint, folder)
zip_path = make_archive("/content/transport_model", "zip", root_dir=folder.parent, base_dir=folder.name)
files.download(zip_path)
```

`make_archive` работает и локально: задайте локальный путь вместо `/content/...` и не импортируйте `google.colab`. Если сохраняете модель для приложения, упакуйте также метаданные препроцессинга. Для продолжения существующего эксперимента сохраните отдельно логи и `.ckpt`; обычный `.pth` не содержит состояния оптимизатора.
