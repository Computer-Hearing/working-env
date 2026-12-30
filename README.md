# Working Env

Фреймворк для экспериментов с классификацией аудио на PyTorch Lightning. Вы задаёте данные и модель, а фреймворк обучает её, выбирает лучший чекпойнт по валидации, оценивает на тесте и экспортирует веса и ONNX.

```bash
python -m pip install -r src/requirements.txt
```

Начните с [быстрого старта](guide/01-start.md) или откройте [оглавление русского гайда](guide/README.md).

Ноутбуки: [минимальный пример](notebooks/01%20quickstart.ipynb) · [дорожное покрытие](notebooks/02%20road%20surface%20RNN.ipynb) · [классификация транспорта](notebooks/03%20transport%20training.ipynb).

Проверка проекта: `python -m unittest discover -s tests -v` из корня репозитория.
