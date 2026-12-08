# Домашнее задание, урок 3: полносвязные нейронные сети

Решения **всех пунктов 1.1–3.2** из `HOMEWORK.md`. За основу взят `FullyConnectedModel` из предоставленного преподавателем `models.py`; собственные функции нужны для воспроизводимых архитектурных экспериментов, проверки переобучения и визуализаций.

## Состав проекта

- `homework_depth_experiments.py` — 1.1: глубины 1, 2, 3, 5, 7 линейных слоёв; 1.2: train/validation/test по эпохам, время, индикатор переобучения, Dropout и BatchNorm.
- `homework_width_experiments.py` — 2.1: четыре ширины `[64,32,16]`, `[256,128,64]`, `[1024,512,256]`, `[2048,1024,512]`; 2.2: grid search (3 схемы × 3 базовых ширины) и heatmap.
- `homework_regularization_experiments.py` — 3.1: отсутствие регуляризации, Dropout 0.1/0.3/0.5, BatchNorm, их комбинация, L2; 3.2: переменный Dropout, послойные коэффициенты, различные momentum, Dropout+BN+L2 и послойные нормы градиентов.
- `models.py` — исходная конфигурируемая модель из занятия.
- `utils/model_utils.py`, `utils/experiment_utils.py`, `utils/visualization_utils.py` — функции архитектуры, обучения, сохранения и графиков.
- `tests/test_experiments.py` — unit-тесты на небольших искусственных данных без интернета.
- `results/`, `plots/`, `models/` — CSV/JSON результаты, PNG графики, лучшие PyTorch checkpoint.

**Примечание:** три числа в примерах из пункта 2.1 считаются **тремя скрытыми линейными слоями**; выходной слой на 10 классов добавляется автоматически, как в исходном `models.py`. В пункте 1 глубина **включает выходной линейный слой**: 1 = без скрытых, 2 = 1 скрытый и т.д.

## Установка на Windows / PyCharm

1. Открой проект в PyCharm с выбранным Python-интерпретатором виртуального окружения.
2. В терминале текущего окружения установи:

   ```powershell
   python -m pip install torch torchvision numpy matplotlib
   ```

   Если `python` не находится, используй полный путь к `.venv\Scripts\python.exe`, как настроено в PyCharm. Для CPU-only версии используй официальный установщик с сайта PyTorch. Требования из занятия с CUDA 12.8 не обязательны для запуска на обычном ноутбуке.

3. Проверь тесты:

   ```powershell
   python -m unittest discover -s tests -v
   ```

## Быстрая проверка работы

`--quick` автоматически использует **512 train / 128 validation / 128 test** наблюдений и позволяет проверить создание графиков и CSV, но результаты **не годятся для серьёзных выводов о лучшей архитектуре**.

```powershell
python homework_depth_experiments.py --quick --datasets mnist --epochs 2
python homework_width_experiments.py --quick --datasets mnist --epochs 2
python homework_regularization_experiments.py --quick --datasets mnist --epochs 2
```

При первом запуске MNIST/CIFAR-10 автоматически загружаются в `data/` (нужен интернет). Для полного запуска по **обоим датасетам**:

```powershell
python homework_depth_experiments.py --epochs 8
python homework_width_experiments.py --epochs 8
python homework_regularization_experiments.py --epochs 8
```

Можно выбрать датасет `--datasets mnist` либо `--datasets cifar10`, эпохи `--epochs 15`, батч `--batch-size 128` и устройство `--device cpu` или `--device cuda`. На CPU большие сети CIFAR-10 требуют значительного времени и памяти; сначала проверь работу в `--quick`.

## Отчёт и интерпретация

Результаты автоматически сохраняются в `results/{depth,width,regularization}_experiments/<dataset>/`, графики в `plots/.../`, лучшие модели в `models/`. В CSV содержатся train/val/test accuracy, время обучения, число параметров и дополнительные показатели. `training_histories.json` содержит показатели по эпохам.

Для всех сравнений лучшая архитектура и эпоха выбираются **по validation accuracy**, а тестовая выборка используется только для оценки и построения требуемых учебным заданием train/test кривых. Это снижает риск подгонки под test. Более строгий исследовательский протокол предполагает один финальный тест после всех экспериментов.

`overfit_epoch` — эвристический индикатор: train loss уменьшается, val loss растёт две эпохи подряд и train−val accuracy ≥ 0.05. Если переобучение не выявлено, пишется пустое значение. Стандартное отклонение validation accuracy за последние три эпохи — приближённая оценка стабильности, не формальный статистический тест.

Для реального отчёта запусти полный режим, затем используй значения из полученных CSV/PNG. **Предсказанные численные результаты заранее не подставляются:** они зависят от компьютера, версий библиотек и обучения.

### Исключения для Git

В `.gitignore` обычно исключают `.venv/`, `__pycache__/`, `data/` (скачиваемые большие датасеты) и `models/*.pth`. CSV и PNG результатов оставляют в репозитории. Файл `requirements.txt` с урока содержит индекс CUDA; он необязателен на машинах без подходящей видеокарты.
