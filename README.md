# nn-framework

Простейший нейросетевой фреймворк на Python для обучения полносвязных сетей.

## Структура

- `nn/` - ядро: слои, model, loss, optimizers, data utilities
- `audio/` - простой загрузчик аудио, MFCC, сбор датасета по папкам жанров
- `utils/` - метрики и история обучения
- `experiments/` - примеры на Iris/MNIST/genre
- `examples/` - простейший XOR

## Быстрый старт

- Установите зависимости: `pip install -r requirements.txt`
- Запустите пример: `python main.py`
- Iris: `python experiments/train_iris.py`
- MNIST: `python experiments/train_mnist.py`
- Music genre: `python experiments/train_music.py data/music`

## API

- Модель: `nn.model.Sequential`
- Слои: `nn.layers.Linear`, `ReLU`, `Sigmoid`, `Softmax`
- Функции потерь: `nn.losses.MSE`, `nn.losses.CrossEntropy`
- Оптимизаторы: `nn.optim.SGD`, `MomentumSGD`, `Adam`
- Данные: `nn.data.Dataset`, `nn.data.DataLoader`

## Особенности

- Создание сети перечислением слоев
- DataLoader с minibatch + shuffle
- Optimizer с SGD/Momentum/Adam
- Gradient clipping в `Sequential.fit(..., clip)`
- Генерация MFCC для музыкальных жанров

## Пример: XOR

```python
from examples.simple_example import run
run()
```
