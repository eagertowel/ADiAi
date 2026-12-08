"""ДЗ урока 3, 2.1–2.2: ширина скрытых слоёв и grid search."""

import argparse
import logging
from pathlib import Path

from utils.experiment_utils import (
    choose_device, fit_model, load_dataset, save_best_model, save_json,
    setup, write_csv
)
from utils.model_utils import build_model, count_parameters
from utils.visualization_utils import (
    comparison_bar, heatmap, training_curves
)

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)

# В примерах преподавателя три значения: это три СКРЫТЫХ слоя
# плюс один линейный выходной классификатор на 10 классов.
WIDTHS = {
    "narrow": [64, 32, 16],
    "medium": [256, 128, 64],
    "wide": [1024, 512, 256],
    "very_wide": [2048, 1024, 512],
}


def run_width_experiments(dataset_name, device, quick=False, epochs=8,
                          batch_size=128, seed=42):
    """Сравнивает четыре ширины и ищет оптимальную по сетке 3x3."""
    bundle = load_dataset(dataset_name, ROOT / "data", batch_size=batch_size,
                          seed=seed, quick=quick)
    results_dir = ROOT / "results" / "width_experiments" / dataset_name
    plots_dir = ROOT / "plots" / "width_experiments" / dataset_name
    rows, histories = [], {}

    # 2.1 - четыре заданные преподавателем архитектуры
    for label, hidden in WIDTHS.items():
        model = build_model(bundle.input_size, bundle.num_classes, hidden)
        n_params = count_parameters(model)
        run = fit_model(model, bundle, epochs=epochs, lr=0.001, device=device)
        histories[label] = run["history"]
        rows.append({
            "model": label, "hidden": str(hidden),
            "parameters": n_params,
            "train_acc": run["train"]["acc"],
            "val_acc": run["val"]["acc"],
            "test_acc": run["test"]["acc"],
            "seconds": round(run["seconds"], 2),
            "best_epoch": run["best_epoch"]
        })
        LOGGER.info("WIDTH %s | params=%d val=%.3f test=%.3f",
                    label, n_params, run["val"]["acc"], run["test"]["acc"])

    write_csv(results_dir / "width_comparison.csv", rows)
    training_curves(histories, plots_dir / "width_learning_curves.png",
                    f"{dataset_name.upper()}: width comparison")
    comparison_bar(rows, "seconds", plots_dir / "width_time.png",
                   "Training time", xlabel="model", ylabel="Seconds")
    comparison_bar(rows, "parameters", plots_dir / "width_parameters.png",
                   "Trainable parameters", xlabel="model", ylabel="Count")

    # 2.2 - Grid Search: три размера x три схемы ширины
    bases = [64, 128, 256]
    schemes = ["expanding", "constant", "narrowing"]
    grid_rows, grid_history = [], {}
    grid_matrix = []
    best = None
    best_run = None

    for scheme in schemes:
        line = []
        for base in bases:
            if scheme == "expanding":
                hidden = [base // 2, base, 2 * base]
            elif scheme == "constant":
                hidden = [base, base, base]
            else:
                hidden = [base * 2, base, base // 2]

            model = build_model(bundle.input_size, bundle.num_classes, hidden)
            run = fit_model(model, bundle, epochs=epochs, lr=0.001, device=device)
            label = f"{scheme}_{base}"
            grid_history[label] = run["history"]
            row = {
                "model": label, "scheme": scheme, "base": base,
                "hidden": str(hidden), "parameters": count_parameters(model),
                "train_acc": run["train"]["acc"],
                "val_acc": run["val"]["acc"],
                "test_acc": run["test"]["acc"],
                "seconds": round(run["seconds"], 2),
                "best_epoch": run["best_epoch"]
            }
            grid_rows.append(row)
            line.append(row["val_acc"])
            if best is None or row["val_acc"] > best["val_acc"]:
                best, best_run = row, run
            LOGGER.info("GRID %s | val=%.3f test=%.3f",
                        label, row["val_acc"], row["test_acc"])
        grid_matrix.append(line)

    write_csv(results_dir / "grid_search.csv", grid_rows)
    save_json(results_dir / "learning_histories.json", {
        "width_comparison": histories, "grid_search": grid_history
    })
    heatmap(grid_matrix, schemes, [str(x) for x in bases],
            plots_dir / "grid_search_heatmap.png",
            f"{dataset_name.upper()}: validation accuracy (grid search)")
    comparison_bar(grid_rows, "val_acc", plots_dir / "grid_search_accuracy.png",
                   "Grid search validation accuracy", xlabel="model")
    save_best_model(ROOT / "models" / f"width_{dataset_name}.pth",
                    best_run, {"dataset": dataset_name, "architecture": best["hidden"]})
    LOGGER.info("BEST WIDTH %s: %s val=%.3f test=%.3f",
                dataset_name, best["model"], best["val_acc"], best["test_acc"])
    return rows, grid_rows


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
        run_width_experiments(name, device, quick=args.quick,
                              epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
