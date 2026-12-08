"""ДЗ урока 3, 1.1–1.2: глубина сети и переобучение на MNIST/CIFAR-10."""

import argparse
import logging
from pathlib import Path

from utils.experiment_utils import (
    choose_device, evaluate, fit_model, load_dataset, overfitting_epoch,
    save_best_model, save_json, setup, write_csv
)
from utils.model_utils import build_model, count_parameters
from utils.visualization_utils import comparison_bar, training_curves

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)

# Здесь глубина = количество nn.Linear, включая выходной слой.
DEPTHS = {1: [], 2: [128], 3: [128, 128],
          5: [128] * 4, 7: [128] * 6}


def run_depth_experiments(dataset_name, device, quick=False, epochs=8,
                          batch_size=128, seed=42):
    """1.1: пять глубин. 1.2: Dropout/BatchNorm и анализ gap."""
    bundle = load_dataset(dataset_name, ROOT / "data", batch_size=batch_size,
                          seed=seed, quick=quick)
    rows = []
    histories = {}
    runs = {}
    output = ROOT / "results" / "depth_experiments" / dataset_name
    plots = ROOT / "plots" / "depth_experiments" / dataset_name

    for depth, hidden in DEPTHS.items():
        model = build_model(bundle.input_size, bundle.num_classes, hidden)
        run = fit_model(model, bundle, epochs=epochs, lr=0.001, device=device)
        label = f"{depth} linear"
        histories[label] = run["history"]
        runs[label] = run
        rows.append({
            "model": label, "linear_layers": depth,
            "hidden_sizes": str(hidden), "parameters": count_parameters(model),
            "train_acc": run["train"]["acc"], "val_acc": run["val"]["acc"],
            "test_acc": run["test"]["acc"],
            "train_test_gap": run["train"]["acc"] - run["test"]["acc"],
            "seconds": round(run["seconds"], 2),
            "best_epoch": run["best_epoch"],
            "overfit_epoch": overfitting_epoch(run["history"])
        })
        LOGGER.info("DEPTH %s | val=%.3f test=%.3f time=%.1fs",
                    label, run["val"]["acc"], run["test"]["acc"], run["seconds"])

    # Оптимальную глубину выбираем ТОЛЬКО по validation.
    best = max(rows, key=lambda row: row["val_acc"])
    best_depth = best["linear_layers"]
    LOGGER.info("%s: лучшая глубина по validation = %s", dataset_name, best_depth)

    # Для анализа переобучения сравниваем лучшую глубину с регуляризацией.
    # Если лучшая модель линейная, для честного сравнения Dropout/BN
    # берём лучшую по validation архитектуру хотя бы с одним скрытым слоем.
    regularization_depth = (best_depth if best_depth >= 2 else
                            max((r for r in rows if r["linear_layers"] >= 2),
                                key=lambda r: r["val_acc"])["linear_layers"])
    selected_hidden = DEPTHS[regularization_depth]
    variants = {
        "baseline": dict(dropout=0.0, batch_norm=False),
        "dropout_0.3": dict(dropout=0.3, batch_norm=False),
        "batch_norm": dict(dropout=0.0, batch_norm=True),
        "dropout+batch_norm": dict(dropout=0.3, batch_norm=True)
    }
    comparison_rows = []
    regularized_histories = {}
    for label, kwargs in variants.items():
        model = build_model(bundle.input_size, bundle.num_classes,
                            selected_hidden, **kwargs)
        run = fit_model(model, bundle, epochs=epochs, lr=0.001, device=device)
        regularized_histories[label] = run["history"]
        comparison_rows.append({
            "model": label, "depth": regularization_depth,
            "train_acc": run["train"]["acc"],
            "val_acc": run["val"]["acc"],
            "test_acc": run["test"]["acc"],
            "gap": run["train"]["acc"] - run["test"]["acc"],
            "seconds": round(run["seconds"], 2),
            "best_epoch": run["best_epoch"],
            "overfit_epoch": overfitting_epoch(run["history"])
        })
        runs[f"reg_{label}"] = run

    regularized_best = max(comparison_rows, key=lambda row: row["val_acc"])
    save_best_model(
        ROOT / "models" / f"depth_{dataset_name}.pth",
        runs[f"reg_{regularized_best['model']}"],
        {"dataset": dataset_name, "best_depth_by_validation": best_depth,
         "regularization_comparison_depth": regularization_depth,
         "regularization": regularized_best["model"]}
    )

    write_csv(output / "depth_comparison.csv", rows)
    write_csv(output / "regularization_at_best_depth.csv", comparison_rows)
    save_json(output / "training_histories.json", {
        "depth": histories, "regularized": regularized_histories
    })
    training_curves(histories, plots / "depth_train_val_test.png",
                    f"{dataset_name.upper()}: accuracy by network depth")
    training_curves(histories, plots / "depth_losses.png",
                    f"{dataset_name.upper()}: cross-entropy loss", metric="loss")
    training_curves(regularized_histories, plots / "regularized_depth.png",
                    f"{dataset_name.upper()}: Dropout and BatchNorm")
    comparison_bar(rows, "seconds", plots / "depth_training_time.png",
                   "Training time by network depth", xlabel="model", ylabel="Seconds")
    return rows, comparison_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["mnist", "cifar10"],
                        choices=["mnist", "cifar10"])
    parser.add_argument("--quick", action="store_true", help="Пробный малый набор")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    setup()
    device = choose_device(args.device)
    LOGGER.info("device=%s, quick=%s", device, args.quick)
    for dataset_name in args.datasets:
        run_depth_experiments(dataset_name, device, quick=args.quick,
                              epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
