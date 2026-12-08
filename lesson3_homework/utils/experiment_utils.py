"""Воспроизводимые наборы данных и циклы обучения/оценки PyTorch."""

from __future__ import annotations

import copy
import csv
import json
import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from utils.model_utils import linear_layers, set_dropout_rates

LOGGER = logging.getLogger(__name__)


def setup(seed: int = 42):
    """Воспроизводимость, формат сообщений и размер CPU-пула."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(preferred="auto"):
    if preferred == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preferred)


@dataclass
class DataBundle:
    name: str
    train_dataset: object
    val_dataset: object
    test_dataset: object
    input_size: int
    num_classes: int
    batch_size: int
    seed: int

    def train_loader(self):
        # BatchNorm1d не принимает batch из одного объекта во время обучения.
        drop_last = (len(self.train_dataset) % self.batch_size == 1)
        return DataLoader(
            self.train_dataset, batch_size=self.batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
            drop_last=drop_last, num_workers=0
        )

    def val_loader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size,
                          shuffle=False, num_workers=0)

    def test_loader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size,
                          shuffle=False, num_workers=0)

    def train_eval_loader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size,
                          shuffle=False, num_workers=0)


def load_dataset(name: str, data_root: Path, batch_size=128,
                 seed=42, quick=False) -> DataBundle:
    """Загружает MNIST/CIFAR-10 и выделяет train/val/test без пересечения.

    --quick ограничивает число наблюдений, чтобы проверить работу кода.
    Обычный режим использует весь датасет.
    """
    from torchvision import datasets, transforms

    name = name.lower().strip()
    root = str(Path(data_root).resolve() / name)
    if name == "mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        dataset_class, input_size = datasets.MNIST, 28 * 28
    elif name == "cifar10":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2023, 0.1994, 0.2010))
        ])
        dataset_class, input_size = datasets.CIFAR10, 32 * 32 * 3
    else:
        raise ValueError("Датасет должен быть 'mnist' или 'cifar10'")

    full_train = dataset_class(root=root, train=True, download=True, transform=transform)
    full_test = dataset_class(root=root, train=False, download=True, transform=transform)

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(full_train), generator=generator).tolist()
    n_val = int(len(full_train) * 0.15)
    val_ids, train_ids = perm[:n_val], perm[n_val:]

    # Ограничения используются только при тестовом --quick.
    if quick:
        train_ids = train_ids[:512]
        val_ids = val_ids[:128]
        test_ids = list(range(min(128, len(full_test))))
    else:
        test_ids = list(range(len(full_test)))

    bundle = DataBundle(
        name=name, train_dataset=Subset(full_train, train_ids),
        val_dataset=Subset(full_train, val_ids),
        test_dataset=Subset(full_test, test_ids),
        input_size=input_size, num_classes=10,
        batch_size=batch_size, seed=seed
    )
    LOGGER.info("%s: train=%s val=%s test=%s, input=%s",
                name, len(bundle.train_dataset), len(bundle.val_dataset),
                len(bundle.test_dataset), input_size)
    return bundle


@torch.inference_mode()
def evaluate(model, loader, device):
    """Средняя ошибка CrossEntropy и accuracy в режиме eval()."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    loss_sum, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        loss_sum += float(criterion(logits, y)) * len(y)
        correct += int((logits.argmax(dim=1) == y).sum())
        total += len(y)
    if total == 0:
        raise ValueError("Пустой датасет")
    return {"loss": loss_sum / total, "acc": correct / total}


def fit_model(model, bundle: DataBundle, epochs: int, lr: float,
              device, weight_decay=0.0, dropout_schedule=None,
              layerwise_dropout=False):
    """Обучает модель, строит train/val/test кривые, выбирает лучший epoch по val.

    Test измеряется для заданных графиков, но НИКОГДА не влияет на
    выбор эпохи/архитектуры. Выбор делается только по validation.
    """
    if epochs <= 0:
        raise ValueError("epochs должен быть положительным")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                 weight_decay=weight_decay)
    history = {key: [] for key in (
        "train_loss", "train_acc", "val_loss", "val_acc",
        "test_loss", "test_acc", "epoch_sec", "dropout_p"
    )}
    gradient_history = {}
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_val_acc, best_val_loss = -1.0, float("inf")
    start_total = time.perf_counter()

    # Создаём loader один раз; у shuffle генератора фиксированный seed.
    train_loader = bundle.train_loader()
    train_eval_loader = bundle.train_eval_loader()
    val_loader = bundle.val_loader()
    test_loader = bundle.test_loader()

    for epoch in range(epochs):
        if dropout_schedule is not None:
            rate = float(dropout_schedule(epoch, epochs))
            rates = set_dropout_rates(model, rate,
                                      decreasing_by_layer=layerwise_dropout)
            history["dropout_p"].append(rates)
        else:
            history["dropout_p"].append([])

        start = time.perf_counter()
        model.train()
        grads_sum = {}
        num_batches = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()

            for layer_index, (_, layer) in enumerate(linear_layers(model), 1):
                key = f"linear_{layer_index}"
                if layer.weight.grad is not None:
                    grads_sum[key] = grads_sum.get(key, 0.0) + float(
                        layer.weight.grad.detach().norm())
            num_batches += 1
            optimizer.step()

        train = evaluate(model, train_eval_loader, device)
        val = evaluate(model, val_loader, device)
        test = evaluate(model, test_loader, device)

        for split, result in (("train", train), ("val", val), ("test", test)):
            history[f"{split}_loss"].append(result["loss"])
            history[f"{split}_acc"].append(result["acc"])
        history["epoch_sec"].append(time.perf_counter() - start)
        for key, value in grads_sum.items():
            gradient_history.setdefault(key, []).append(value / max(num_batches, 1))

        improved = (val["acc"] > best_val_acc or
                    (val["acc"] == best_val_acc and val["loss"] < best_val_loss))
        if improved:
            best_val_acc = val["acc"]
            best_val_loss = val["loss"]
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())

        LOGGER.info("%s epoch %d/%d train %.3f val %.3f test %.3f",
                    bundle.name, epoch + 1, epochs,
                    train["acc"], val["acc"], test["acc"])

    elapsed = time.perf_counter() - start_total
    model.load_state_dict(best_state)
    final_train = evaluate(model, train_eval_loader, device)
    final_val = evaluate(model, val_loader, device)
    final_test = evaluate(model, test_loader, device)
    history["gradient_norms"] = gradient_history
    return {
        "model": model, "history": history, "seconds": elapsed,
        "best_epoch": best_epoch, "train": final_train,
        "val": final_val, "test": final_test,
        "val_stability_std": float(np.std(history["val_acc"][-min(3, epochs):])),
    }


def overfitting_epoch(history, gap_threshold=0.05):
    """Эвристика: train улучшается, а val loss растёт 2 эпохи подряд.

    Возвращает первую такую эпоху либо None. Это индикатор, не доказательство.
    """
    tl = history["train_loss"]
    vl = history["val_loss"]
    ta = history["train_acc"]
    va = history["val_acc"]
    for i in range(2, len(vl)):
        if (tl[i] < tl[i-1] < tl[i-2] and
                vl[i] > vl[i-1] > vl[i-2] and
                (ta[i] - va[i]) >= gap_threshold):
            return i + 1
    return None


def write_csv(path, rows):
    """CSV с автоматически подобранными столбцами (Excel откроет UTF-8-BOM)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row.keys()))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)


def save_best_model(path, run, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": run["model"].state_dict(),
        "best_epoch": run["best_epoch"],
        "train_metrics": run["train"],
        "val_metrics": run["val"],
        "test_metrics": run["test"],
        "config": extra or {}
    }, path)
