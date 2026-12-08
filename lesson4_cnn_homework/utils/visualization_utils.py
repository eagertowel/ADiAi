"""Графики, матрицы ошибок и активации для лабораторной."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from .training_utils import ROOT


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def training_curves(histories, path, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, rows in histories.items():
        ep = [r['epoch'] for r in rows]
        axes[0].plot(ep, [r['train_accuracy'] for r in rows], label=name+' train')
        axes[0].plot(ep, [r['test_accuracy'] for r in rows], linestyle='--', label=name+' test')
        axes[1].plot(ep, [r['test_loss'] for r in rows], label=name)
    axes[0].set_ylabel('Accuracy'); axes[1].set_ylabel('Test loss')
    for ax in axes:
        ax.set_xlabel('Epoch'); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=145); plt.close(fig)


def gradient_curves(histories, path, title):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, rows in histories.items():
        values = [r['grad_first'] for r in rows]
        if all(v is not None and v > 0 for v in values):
            ax.semilogy([r['epoch'] for r in rows], values, label=name + ' first conv/linear')
    ax.set_title(title); ax.set_xlabel('Epoch'); ax.set_ylabel('Gradient L2 norm (log)')
    ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=145); plt.close(fig)


def plot_confusion(model, loader, device, path, title):
    truth, predictions = [], []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            truth.extend(y.tolist())
            predictions.extend(logits.argmax(1).cpu().tolist())
    cm = confusion_matrix(truth, predictions, labels=list(range(10)))
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=list(range(10))).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(title); fig.tight_layout(); fig.savefig(path, dpi=145); plt.close(fig)


def feature_maps(model, loader, device, layer, path, title):
    """Сохраняет до 8 карт активации выбранного слоя через forward hook."""
    outputs = []
    handle = layer.register_forward_hook(lambda module, args, result: outputs.append(result.detach().cpu()))
    try:
        model.eval()
        x, _ = next(iter(loader))
        with torch.no_grad():
            model(x[:1].to(device))
    finally:
        handle.remove()
    if not outputs:
        return
    channels = outputs[0][0][:8].numpy()
    fig, axes = plt.subplots(2, 4, figsize=(8, 4.2))
    for i, ax in enumerate(axes.flat):
        if i < len(channels):
            ax.imshow(channels[i], cmap='viridis'); ax.set_title(f'Channel {i}', fontsize=9)
        ax.axis('off')
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=145); plt.close(fig)


def bar_plot(rows, key, label_key, path, title, ylabel):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [str(r[label_key]) for r in rows]
    values = [float(r[key]) for r in rows]
    bars = ax.bar(labels, values)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2, value, f'{value:.3f}', ha='center', va='bottom', fontsize=8)
    ax.set_title(title); ax.set_ylabel(ylabel); ax.tick_params(axis='x', rotation=20)
    fig.tight_layout(); fig.savefig(path, dpi=145); plt.close(fig)
