# Оценка и сравнение моделей

## Кривые обучения

```python
run.plot_history()  # Loss, Accuracy, F1: train и val.
fig = run.plot_history(show=False)
fig.savefig("training_history.png", dpi=150, bbox_inches="tight")
```

Метод читает `metrics.csv` из `run.log_dir` и требует стандартный CSV-логгер. Метрики train и val могут находиться в разных строках: при ручном чтении удаляйте пропуски отдельно для каждого столбца. Если train аугментируется, сравниваются метрики на аугментированных train-батчах и чистых val-батчах, а не два одинаковых режима оценки.

## Метрики и предсказания на test

```python
print(run.test_best())  # test_loss, test_acc, test_f1 и, для нескольких голов, метрики по головам.
predictions = run.predict_best()
```

Оба вызова загружают лучший чекпойнт. `predict_best()` возвращает словарь `имя_головы → {"pred": Tensor, "true": Tensor}` на CPU. Для multiclass это ID классов, для multilabel — бинарные матрицы, порог по логитам равен `0` (вероятность `0.5`). Метод не возвращает вероятности: для подбора своего порога получите логиты из модели отдельным прогоном.

Для одной multiclass-головы:

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

head = "logits"
result = run.predict_best()[head]
truth, predicted = result["true"].numpy(), result["pred"].numpy()
ids = np.arange(data.tasks[head].num_classes)
names = list(data.class_names[head] or map(str, ids))
report = classification_report(
    truth, predicted, labels=ids, target_names=names,
    output_dict=True, zero_division=0,
)
print(pd.DataFrame({name: report[name] for name in names}).T.round(3))
print("Macro F1:", report["macro avg"]["f1-score"])
ConfusionMatrixDisplay.from_predictions(
    truth, predicted, labels=ids, display_labels=names,
    normalize="true", xticks_rotation=90, values_format=".2f",
)
plt.tight_layout()
plt.show()
```

Для именованной multiclass-головы замените `head`. Для multilabel используйте `classification_report` на двух бинарных матрицах с `target_names` в порядке столбцов, либо `multilabel_confusion_matrix` вместо общей матрицы ошибок.

## Эксперимент с `nothing` и без него

1. Оставьте **одни и те же транспортные записи** в обеих версиях каждого сплита. В версии на 15 классов удалите строки `nothing`, столбец one-hot и его имя. Сохраните порядок оставшихся примеров. Если вы строите набор заново, разделяйте исходные записи до нарезки окон.
2. Обучите модели с одинаковой архитектурой (кроме размера выхода), настройками и аугментацией; по возможности повторите с несколькими seed. Подберите параметры на val.
3. Сравните F1 на **одних и тех же транспортных тестовых клипах**, сопоставив классы по именам, а примеры по ID или заранее гарантированному порядку. Прогноз `nothing` на транспортном клипе — ошибка, его нельзя заменять вторым по вероятности классом.
4. Отдельно оцените ложные срабатывания на фоновых тестовых клипах, а для приложения — и на непрерывных фоновых записях. У модели без `nothing` для отказа нужна отдельная логика, например порог уверенности, подобранный на val. Сравнивайте ложные срабатывания при сопоставимой полноте обнаружения транспорта.

Пример парного стратифицированного bootstrap для **разности** F1. Здесь `truth`, `pred_with` и `pred_without` — выровненные одномерные массивы имён на общем транспортном test, а `transport_names` — все транспортные классы. Передав `["truck_braking"]` вместо `transport_names`, получите интервал для одного класса.

```python
import numpy as np
from sklearn.metrics import f1_score


def paired_f1_interval(truth, pred_with, pred_without, labels, n_boot=2000, seed=42):
    y, a, b = map(np.asarray, (truth, pred_with, pred_without))
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == name) for name in np.unique(y)]

    def delta(indices):
        kwargs = dict(labels=labels, average="macro", zero_division=0)
        return f1_score(y[indices], a[indices], **kwargs) - f1_score(y[indices], b[indices], **kwargs)

    samples = [delta(np.concatenate([rng.choice(g, len(g), replace=True) for g in groups]))
               for _ in range(n_boot)]
    return delta(np.arange(len(y))), tuple(np.quantile(samples, [0.025, 0.975]))


difference, interval = paired_f1_interval(truth, pred_with, pred_without, transport_names)
print(f"Δ macro-F1: {difference:.4f}, 95% ДИ: [{interval[0]:.4f}, {interval[1]:.4f}]")
```

Этот вариант предполагает независимые клипы и фиксирует число примеров каждого класса. Если клипы нарезаны из одних исходников, вместо пересэмплирования отдельных клипов пересэмплируйте **целые записи** и переносите их окна вместе. Интервал на одном test отражает вариацию выборки, а не разброс от повторного обучения. Если проверяете интервал сразу по многим классам, не трактуйте каждый из них как результат одной заранее выбранной проверки.
