"""Задание 1.1 (MNIST) и 1.2 (CIFAR-10): FC, CNN, ResidualCNN."""
import argparse
import json
import time
from pathlib import Path
import torch
from models.fc_models import FCClassifier
from models.cnn_models import SimpleCNN, ResidualCNN
from utils.training_utils import ROOT, setup, get_loaders, fit, count_parameters, inference_time
from utils.visualization_utils import write_csv, training_curves, gradient_curves, plot_confusion, bar_plot


def experiment(dataset, args, device):
    train, test, channels, size = get_loaders(dataset, args.batch_size, args.train_limit, args.test_limit, args.quick)
    if dataset == 'mnist':
        candidates = {
            'FC 4 layers': FCClassifier(channels, size, (256,128,64)),
            'Simple CNN': SimpleCNN(channels),
            'Residual CNN': ResidualCNN(channels),
        }
    else:
        candidates = {
            'FC deep': FCClassifier(channels, size, (512,256,128,64)),
            'Residual CNN': ResidualCNN(channels, regularized=False),
            'Residual CNN + reg': ResidualCNN(channels, regularized=True),
        }
    folder = ROOT / 'results' / (dataset + '_comparison')
    folder.mkdir(parents=True, exist_ok=True)
    histories = {}
    summary = []
    for name, model in candidates.items():
        # Same seed, number of epochs, batch size, LR, optimizer for each.
        torch.manual_seed(args.seed)
        start = time.perf_counter()
        rows = fit(model, train, test, args.epochs, args.lr,
                   weight_decay=1e-4 if name.endswith('+ reg') else 0,
                   device=device, name=f'{dataset}/{name}')
        duration = time.perf_counter() - start
        infer_seconds, n = inference_time(model, test, device)
        write_csv(folder / (name.replace(' ', '_').replace('+', 'plus') + '_history.csv'), rows)
        histories[name] = rows
        final = rows[-1]
        summary.append({
            'dataset': dataset, 'model': name,
            'parameters': count_parameters(model),
            'train_accuracy': round(final['train_accuracy'], 5),
            'test_accuracy': round(final['test_accuracy'], 5),
            'accuracy_gap': round(final['train_accuracy'] - final['test_accuracy'], 5),
            'train_seconds_total': round(sum(r['train_seconds'] for r in rows), 3),
            'experiment_seconds_total': round(duration, 3),
            'inference_seconds_total': round(infer_seconds, 3),
            'inference_ms_per_image': round(infer_seconds / max(n,1) * 1000, 5),
            'first_gradient_last_epoch': final['grad_first'],
            'last_gradient_last_epoch': final['grad_last'],
        })
        if dataset == 'cifar10':
            plot_confusion(model, test, device, ROOT/'plots'/f'confusion_{name.replace(" ", "_")}.png',
                           dataset + ' ' + name)
        if args.save_models:
            path = ROOT/'checkpoints'/f'{dataset}_{name.replace(" ", "_")}.pth'
            torch.save(model.state_dict(), path)
    write_csv(folder/'summary.csv', summary)
    training_curves(histories, ROOT/'plots'/f'{dataset}_comparison_curves.png', dataset+' FC vs CNN')
    gradient_curves(histories, ROOT/'plots'/f'{dataset}_gradient_flow.png', dataset+' gradient flow')
    bar_plot(summary, 'test_accuracy', 'model', ROOT/'plots'/f'{dataset}_test_accuracy.png',
             dataset+' test accuracy', 'Accuracy')
    print('\n', dataset.upper(), 'COMPARISON:')
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['mnist','cifar10','both','synthetic'], default='both')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train-limit', type=int, default=0)
    parser.add_argument('--test-limit', type=int, default=0)
    parser.add_argument('--quick', action='store_true', help='короткий запуск для проверки')
    parser.add_argument('--save-models', action='store_true')
    args = parser.parse_args()
    if args.quick and args.epochs == 5:
        args.epochs = 1
    device = setup(args.seed)
    print('DEVICE:', device)
    datasets = ['mnist','cifar10'] if args.dataset == 'both' else [args.dataset]
    for dataset in datasets:
        experiment(dataset, args, device)


if __name__ == '__main__':
    main()
