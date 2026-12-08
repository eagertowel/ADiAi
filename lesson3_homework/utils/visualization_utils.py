"""Графики для анализа глубины, ширины и регуляризации без seaborn."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils.model_utils import linear_layers


def training_curves(histories, path, title, metric="acc"):
    """Кривые train/val/test каждого эксперимента на отдельных панелях."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(histories)
    ncols = 2 if len(names) > 1 else 1
    nrows = int(np.ceil(len(names) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(7 * ncols, 3.5 * nrows),
                            squeeze=False)
    for ax, name in zip(axs.ravel(), names):
        history = histories[name]
        for split in ("train", "val", "test"):
            y = history[f"{split}_{metric}"]
            ax.plot(range(1, len(y) + 1), y, label=split)
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy" if metric == "acc" else "Cross-entropy loss")
        ax.grid(alpha=0.25)
        ax.legend()
    for ax in axs.ravel()[len(names):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def comparison_bar(rows, column, path, title, xlabel="Model", ylabel=None):
    """Сравнение моделей столбиками (время, точность, число параметров)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(8, len(rows) * 1.15), 4.5))
    labels = [str(row[xlabel]) for row in rows]
    values = [float(row[column]) for row in rows]
    x = np.arange(len(labels))
    ax.bar(x, values)
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel or column)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def heatmap(matrix, row_labels, column_labels, path, title):
    """Тепловая карта grid search или статистики слоёв."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(max(6, len(column_labels) * 1.35),
                                    max(4, len(row_labels) * 0.75)))
    image = ax.imshow(array, cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(len(column_labels)), column_labels)
    ax.set_yticks(np.arange(len(row_labels)), row_labels)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Value")
    for i in range(array.shape[0]):
        for j in range(array.shape[1]):
            if np.isfinite(array[i, j]):
                ax.text(j, i, f"{array[i, j]:.3f}",
                        ha="center", va="center", fontsize=9,
                        color="white" if image.norm(array[i, j]) > 0.55 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def weights_histograms(models, path, title):
    """Распределения параметров линейных слоёв для каждого метода."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = list(models.items())
    ncols = 2
    nrows = int(np.ceil(len(entries) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(11, 3 * nrows), squeeze=False)
    for ax, (name, model) in zip(axs.ravel(), entries):
        weights = np.concatenate([
            layer.weight.detach().float().cpu().numpy().ravel()
            for _, layer in linear_layers(model)
        ])
        # Большие сети: показываем равномерную выборку весов.
        if len(weights) > 30000:
            indices = np.linspace(0, len(weights) - 1, 30000, dtype=int)
            weights = weights[indices]
        ax.hist(weights, bins=45)
        ax.set_title(name)
        ax.set_xlabel("Weight value")
        ax.set_ylabel("Count")
        ax.grid(alpha=0.2)
    for ax in axs.ravel()[len(entries):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def layerwise_heatmap(stats_by_run, path, title):
    """Средняя норма градиента на каждом линейном слое."""
    labels = list(stats_by_run)
    max_layers = max((len(v) for v in stats_by_run.values()), default=0)
    data = np.full((len(labels), max_layers), np.nan)
    for row_i, name in enumerate(labels):
        vals = list(stats_by_run[name])
        data[row_i, :len(vals)] = vals
    heatmap(data, labels,
            [f"Layer {i + 1}" for i in range(max_layers)],
            path, title)
