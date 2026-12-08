"""ДЗ урока 3, 3.1–3.2: регуляризация и адаптивные методы."""

import argparse
import logging
from pathlib import Path

import numpy as np

from utils.experiment_utils import (
    choose_device, fit_model, load_dataset, overfitting_epoch,
    save_best_model, save_json, setup, write_csv
)
from utils.model_utils import build_model, count_parameters, layer_weight_stats
from utils.visualization_utils import (
    comparison_bar, layerwise_heatmap, training_curves, weights_histograms
)

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)
HIDDEN = [256, 128, 64]


def rate_schedule(epoch, total_epochs):
    """Линейно увеличивает Dropout с 0.1 до 0.5."""
    return 0.1 + (0.4 * epoch / max(total_epochs - 1, 1))


def summarize_run(label, run, params):
    """Метрики сравнения, включая стабильность и разрыв train/test."""
    return {
        "model": label,
        "parameters": params,
        "train_acc": run["train"]["acc"],
        "val_acc": run["val"]["acc"],
        "test_acc": run["test"]["acc"],
        "train_test_gap": run["train"]["acc"] - run["test"]["acc"],
        "val_accuracy_std_last3": run["val_stability_std"],
        "seconds": round(run["seconds"], 2),
        "best_epoch": run["best_epoch"],
        "overfit_epoch": overfitting_epoch(run["history"])
    }


def gradient_layer_summary(run):
    """Усреднённая норма градиента каждого линейного слоя."""
    return [float(np.mean(values)) for values
            in run["history"]["gradient_norms"].values()]


def run_regularization_experiments(dataset_name, device, quick=False,
                                   epochs=8, batch_size=128, seed=42):
    """3.1: фиксированная регуляризация, 3.2: адаптивная и послойная."""
    bundle = load_dataset(dataset_name, ROOT / "data", batch_size=batch_size,
                          seed=seed, quick=quick)
    output = ROOT / "results" / "regularization_experiments" / dataset_name
    plots = ROOT / "plots" / "regularization_experiments" / dataset_name

    # 3.1 - Семь техник при одной архитектуре
    settings = {
        "none": dict(dropout=0.0, batch_norm=False, weight_decay=0.0),
        "dropout_0.1": dict(dropout=0.1, batch_norm=False, weight_decay=0.0),
        "dropout_0.3": dict(dropout=0.3, batch_norm=False, weight_decay=0.0),
        "dropout_0.5": dict(dropout=0.5, batch_norm=False, weight_decay=0.0),
        "batch_norm": dict(dropout=0.0, batch_norm=True, weight_decay=0.0),
        "batch_norm+dropout": dict(dropout=0.3, batch_norm=True, weight_decay=0.0),
        "l2_weight_decay": dict(dropout=0.0, batch_norm=False, weight_decay=1e-4)
    }
    rows, histories, trained_models, grad_stats, layer_rows = [], {}, {}, {}, []

    for name, cfg in settings.items():
        model = build_model(bundle.input_size, bundle.num_classes, HIDDEN,
                            dropout=cfg["dropout"], batch_norm=cfg["batch_norm"])
        run = fit_model(model, bundle, epochs=epochs, lr=0.001, device=device,
                        weight_decay=cfg["weight_decay"])
        rows.append(summarize_run(name, run, count_parameters(model)))
        histories[name] = run["history"]
        trained_models[name] = run["model"]
        grad_stats[name] = gradient_layer_summary(run)
        for layer, stats in layer_weight_stats(model).items():
            layer_rows.append({"model": name, "layer": layer, **stats})
        LOGGER.info("REG %s val=%.3f test=%.3f std=%.4f",
                    name, run["val"]["acc"], run["test"]["acc"],
                    run["val_stability_std"])

    write_csv(output / "regularization_comparison.csv", rows)
    write_csv(output / "weights_by_layer.csv", layer_rows)
    training_curves(histories, plots / "regularization_learning_curves.png",
                    f"{dataset_name.upper()}: regularization comparison")
    weights_histograms(trained_models, plots / "weight_distributions.png",
                       f"{dataset_name.upper()}: distributions of weights")
    layerwise_heatmap(grad_stats, plots / "regularization_gradient_by_layer.png",
                      "Mean gradient norm by layer")
    comparison_bar(rows, "val_accuracy_std_last3",
                   plots / "training_stability.png",
                   "Validation accuracy stability (last 3 epochs)",
                   xlabel="model", ylabel="Standard deviation")

    # 3.2 - расписание Dropout, разный momentum и комбинация методов
    adaptive = {
        "dropout_schedule": dict(dropout=0.1, batch_norm=False,
                                 momentum=0.1, weight_decay=0.0,
                                 schedule=True, per_layer=False),
        "schedule_layerwise": dict(dropout=0.1, batch_norm=False,
                                   momentum=0.1, weight_decay=0.0,
                                   schedule=True, per_layer=True),
        "bn_momentum_0.01": dict(dropout=0.0, batch_norm=True,
                                 momentum=0.01, weight_decay=0.0,
                                 schedule=False, per_layer=False),
        "bn_momentum_0.1": dict(dropout=0.0, batch_norm=True,
                                momentum=0.1, weight_decay=0.0,
                                schedule=False, per_layer=False),
        "bn_momentum_0.5": dict(dropout=0.0, batch_norm=True,
                                momentum=0.5, weight_decay=0.0,
                                schedule=False, per_layer=False),
        "combined_bn_dropout_l2": dict(dropout=0.1, batch_norm=True,
                                        momentum=0.1, weight_decay=1e-4,
                                        schedule=True, per_layer=True)
    }
    adaptive_rows, adaptive_history, adaptive_grad = [], {}, {}
    adaptive_layers = []
    best_row, best_run = None, None

    for name, cfg in adaptive.items():
        model = build_model(bundle.input_size, bundle.num_classes, HIDDEN,
                            dropout=cfg["dropout"],
                            batch_norm=cfg["batch_norm"],
                            momentum=cfg["momentum"])
        run = fit_model(
            model, bundle, epochs=epochs, lr=0.001, device=device,
            weight_decay=cfg["weight_decay"],
            dropout_schedule=rate_schedule if cfg["schedule"] else None,
            layerwise_dropout=cfg["per_layer"]
        )
        row = summarize_run(name, run, count_parameters(model))
        adaptive_rows.append(row)
        adaptive_history[name] = run["history"]
        adaptive_grad[name] = gradient_layer_summary(run)
        for layer, stats in layer_weight_stats(model).items():
            adaptive_layers.append({"model": name, "layer": layer, **stats})
        if best_row is None or row["val_acc"] > best_row["val_acc"]:
            best_row, best_run = row, run
        LOGGER.info("ADAPTIVE %s val=%.3f test=%.3f", name,
                    run["val"]["acc"], run["test"]["acc"])

    write_csv(output / "adaptive_regularization.csv", adaptive_rows)
    write_csv(output / "adaptive_layers.csv", adaptive_layers)
    save_json(output / "histories.json", {
        "regularization": histories, "adaptive": adaptive_history
    })
    training_curves(adaptive_history, plots / "adaptive_learning_curves.png",
                    f"{dataset_name.upper()}: adaptive regularization")
    layerwise_heatmap(adaptive_grad, plots / "adaptive_gradient_by_layer.png",
                      "Adaptive regularization: gradient norms by layer")
    save_best_model(ROOT / "models" / f"regularization_{dataset_name}.pth",
                    best_run, {"dataset": dataset_name, "method": best_row["model"],
                               "hidden_sizes": HIDDEN})
    LOGGER.info("BEST REG %s: %s (validation %.3f)",
                dataset_name, best_row["model"], best_row["val_acc"])
    return rows, adaptive_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["mnist", "cifar10"],
                        choices=["mnist", "cifar10"])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    setup()
    device = choose_device(args.device)
    LOGGER.info("device=%s, quick=%s", device, args.quick)
    for name in args.datasets:
        run_regularization_experiments(name, device, quick=args.quick,
                                       epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
