# Домашняя работа, урок 4 — Свёрточные нейронные сети (CNN)

Реализованы все пункты из `HOMEWORK(1).md` преподавателя:

| Пункт | Файл | Что проверяется |
|---|---|---|
| 1.1 | `homework_cnn_vs_fc_comparison.py` | FC / SimpleCNN / ResidualCNN на MNIST: точность, время, параметры, кривые |
| 1.2 | `homework_cnn_vs_fc_comparison.py` | Глубокая FC и 2 ResidualCNN на CIFAR-10: accuracy, train/test gap, confusion matrix, gradient flow |
| 2.1 | `homework_cnn_architecture_analysis.py` | Ядра 3×3, 5×5, 7×7, 1×1+3×3 с **одинаковым** числом параметров и активации |
| 2.2 | `homework_cnn_architecture_analysis.py` | CNN с 2, 4, 6 свёртками и с Residual: feature maps, градиенты, accuracy |
| 3.1 | `homework_custom_layers_experiments.py` | GatedConv, ChannelAttention, LearnableSwish, MixedPool и комбинация |
| 3.2 | `homework_custom_layers_experiments.py` | Basic / Bottleneck / Wide Residual: время, параметры, устойчивость |

Все графики и CSV создаются **после запуска**. Они не приложены как якобы полученные на реальных датасетах. PyTorch-модели, конфигурации и результаты зависят от оборудования и числа эпох.

## Установка

Открой папку `lesson4_cnn_homework` как проект в PyCharm. Используй виртуальное окружение PyCharm и установи:

```powershell
python -m pip install -r requirements.txt
```

Если PowerShell не видит `python`, запусти `py -m pip install -r requirements.txt` либо путь к `\.venv\Scripts\python.exe` в папке проекта. Убедись, что выбран тот же интерпретатор, что в настройках PyCharm.

## Проверка без скачивания датасетов (не годится для окончательных выводов)

```powershell
python -m unittest discover -s tests -v
python homework_cnn_vs_fc_comparison.py --dataset synthetic --quick --epochs 1
python homework_cnn_architecture_analysis.py --dataset synthetic --quick --epochs 1
python homework_custom_layers_experiments.py --dataset synthetic --quick --epochs 1
```

`synthetic` содержит искусственные данные только для проверки работоспособности кода. При выполнении на реальных наборах результаты в `results/` будут перезаписаны в соответствующих папках.

## Полные эксперименты на реальных датасетах

```powershell
python homework_cnn_vs_fc_comparison.py --dataset both --epochs 5
python homework_cnn_architecture_analysis.py --dataset mnist --epochs 5
python homework_custom_layers_experiments.py --dataset mnist --epochs 5
```

Для анализа архитектуры и кастомных слоёв дополнительно можно запустить `--dataset cifar10`.

При первом запуске реальных датасетов автоматически скачиваются MNIST и CIFAR-10 в `data/` (необходим интернет). Если нет мощного GPU, можно сначала ограничить объём: `--train-limit 5000 --test-limit 1000 --epochs 3` (это уже неполный эксперимент, укажи это в отчёте). Аргумент `--quick` использует малые подвыборки и по умолчанию 1 эпоху.

## Структура

- `models/fc_models.py` — полносвязная модель;
- `models/cnn_models.py` — CNN, Residual и экспериментальные свёртки;
- `models/custom_layers.py` — четыре кастомных слоя и классификатор;
- `utils/training_utils.py` — датасеты, обучение, измерение времени, градиенты;
- `utils/visualization_utils.py` — графики, карты активаций и матрицы ошибок;
- `tests/test_lab.py` — unit-тесты и gradient check;
- `results/` — CSV-таблицы;
- `plots/` — PNG-графики.

## Важные особенности

1. Для сравнения ядер 3×3/5×5/7×7 используется **общее по размеру обучаемое ядро 7×7**, которое уменьшается при свёртке через `adaptive_avg_pool2d`. Это позволяет строго сохранить одинаковое число обучаемых параметров для всех четырёх вариантов. Это *не* эквивалент четырём независимым стандартным `Conv2d`: фильтр изменяется преобразованием шаблона. В отчёте следует указать методику.
2. В отчёте время инференса измерено на всей тестовой выборке; `inference_ms_per_image` — общее время, разделённое на число изображений. `train_seconds_total` суммирует длительности обучающих эпох.
3. При сравнении MNIST/CIFAR одни и те же размер батча, число эпох, LR, CrossEntropy и Adam. В регуляризованном варианте CIFAR дополнительно есть BatchNorm, Dropout и `weight_decay`.
4. Значения `test_accuracy` по эпохам дают оценку динамики. Чтобы не подбирать архитектуру по тесту, в серьёзном исследовании желательно дополнительно выделить валидационную выборку. Здесь для сопоставимости с формулировкой домашнего задания и уроком 4 используется официальный test.
5. `gradient flow` измеряется как норма градиента весов первой и последней свёртки/линейного слоя за эпоху. Это диагностические показатели, а не доказательство наличия или отсутствия vanishing/exploding gradients.
6. Кастомный `LearnableSwish` реализует явный `forward`/`backward` через `torch.autograd.Function`. Для остальных кастомных слоёв `backward` автоматически строит autograd из операций PyTorch; тесты проверяют градиенты всех параметров.

## Как писать выводы

Открой `results/mnist_comparison/summary.csv`, `results/cifar10_comparison/summary.csv`, `results/architecture_analysis/*.csv`, `results/custom_layers/summary.csv` и `results/residual_blocks/summary.csv`. Сравни **реальную** точность, затраты времени, объём параметров и разницу train/test; картинки находятся в `plots/`.

## Исходные материалы

Решение создано по `HOMEWORK(1).md` (урок 4) с опорой на материалы `datasets(1).py`, `models(1).py`, `trainer(1).py`, `utils(1).py`, `README(1).md`, `example.py`.
