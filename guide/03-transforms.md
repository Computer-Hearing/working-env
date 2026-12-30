# Нормализация и аугментация

## Нормализация

По умолчанию загрузчики рассчитывают одно скалярное среднее и стандартное отклонение по train до аугментации. Одинаковые значения применяются ко всем выборкам. `data.normalization` возвращает `(mean, std)`. Для NPZ статистика берётся по используемым кадрам, без нулей, добавленных загрузчиком при дополнении до `data_shape`. На инференсе используйте те же числа и тот же порядок действий: сначала обрезка, затем стандартизация, затем дополнение нормализованного входа нулями и выбор `layout`.

Чтобы повторить нормализацию другого запуска, передайте `normalization=(mean, std)` в загрузчик. Для обхода стандартизации передайте `normalization=(0.0, 1.0)`. Для сравнения двух моделей можно фиксировать статистику, рассчитанную на общей части train; не подбирайте её на test.

## Аугментация готовых спектрограмм

В `load_npz` и `load_npz_splits`:

| Настройки | Поведение на train |
| --- | --- |
| По умолчанию | Две случайные маски времени, две маски частоты и масштабирование нормализованных значений в диапазоне `0.8–1.2` |
| `train_transform=...` | Только пользовательская функция; встроенная аугментация не добавляется |
| `augment_train=False`, без `train_transform` | Без аугментации |

`val` и `test` не аугментируются. Пользовательский transform получает нормализованный тензор `[mel, time]` после обрезки и дополнения и возвращает тензор той же формы. Преобразование в `conv` или `sequence` происходит после него.

```python
import torch
from torch import nn
from torchaudio.transforms import FrequencyMasking, TimeMasking

USE_AUGMENTATION = True
TIME_MASK_PARAM = 20
FREQ_MASK_PARAM = 12
GAIN_RANGE = (0.8, 1.2)
NOISE_SIGMA = 0.0


class SpecScaleNoise(nn.Module):
    def forward(self, spec):
        spec = spec * spec.new_empty(()).uniform_(*GAIN_RANGE)
        if NOISE_SIGMA > 0:
            spec = spec + torch.randn_like(spec) * NOISE_SIGMA
        return spec


train_transform = nn.Sequential(
    TimeMasking(TIME_MASK_PARAM), TimeMasking(TIME_MASK_PARAM),
    FrequencyMasking(FREQ_MASK_PARAM), FrequencyMasking(FREQ_MASK_PARAM),
    SpecScaleNoise(),
) if USE_AUGMENTATION else None
```

Добавьте `train_transform=train_transform, augment_train=False` в вызов загрузчика: тогда выключатель выключает ещё и встроенную аугментацию. Для одной операции передайте, например, `train_transform=TimeMasking(20)`. Для ноутбуков начните с `num_workers=0`; при использовании процессов загрузчика на Windows пользовательский callable лучше вынести в импортируемый модуль.

Масштабирование log-mel не эквивалентно изменению громкости WAV. Гауссов шум в признаках не эквивалентен записи улицы. Не добавляйте сразу все преобразования: сравните с вариантом без аугментации и смотрите F1 проблемных классов на val.

## Аугментация волны

В `load_audio` передайте `transform` вместо `train_transform`. Он вызывается только на train с аргументами `samples` и `sample_rate`, после загрузки звука и до расчёта mel. Статистика train считается без аугментации.

```python
from audiomentations import AddGaussianNoise, Compose, Gain

wave_transform = Compose([
    Gain(min_gain_db=-4, max_gain_db=4, p=0.5),
    AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.01, p=0.25),
])
# Добавьте transform=wave_transform в вызов load_audio(...).
```
