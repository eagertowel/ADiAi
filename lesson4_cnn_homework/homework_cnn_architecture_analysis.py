"""Задание 2.1: ядра свёртки; 2.2: глубина и Residual-связи."""
import argparse
import json
import torch
from models.cnn_models import KernelComparisonCNN, DepthCNN
from utils.training_utils import ROOT, setup, get_loaders, fit, count_parameters
from utils.visualization_utils import (write_csv, training_curves, gradient_curves,
                                        feature_maps, bar_plot)


def run_kernel_experiments(train, test, channels, args, device):
    """Константный бюджет параметров благодаря обучаемому фильтру-шаблону 7x7."""
    histories, results = {}, []
    for kernel in ('3x3','5x5','7x7','1x1+3x3'):
        torch.manual_seed(args.seed)
        model = KernelComparisonCNN(channels, kernel=kernel)
        history = fit(model, train, test, args.epochs, args.lr, device=device, name='kernel/'+kernel)
        histories[kernel] = history
        last = history[-1]
        results.append({
            'kernel': kernel, 'parameters': count_parameters(model),
            'receptive_field_one_layer': '1 and 3' if kernel == '1x1+3x3' else int(kernel[0]),
            'train_accuracy': last['train_accuracy'], 'test_accuracy': last['test_accuracy'],
            'train_seconds_total': sum(x['train_seconds'] for x in history),
        })
        feature_maps(model, test, device, model.conv1,
                     ROOT/'plots'/f'kernel_{kernel.replace("+", "plus")}_activations.png',
                     'First layer activations: '+kernel)
        write_csv(ROOT/'results'/'architecture_analysis'/f'kernel_{kernel.replace("+", "plus")}_history.csv',history)
    assert len({row['parameters'] for row in results}) == 1, 'Kernel params must match exactly'
    write_csv(ROOT/'results'/'architecture_analysis'/'kernel_summary.csv',results)
    training_curves(histories, ROOT/'plots'/'kernels_curves.png', 'Kernel size comparison')
    bar_plot(results, 'test_accuracy', 'kernel', ROOT/'plots'/'kernels_accuracy.png',
             'Kernel size: test accuracy', 'Accuracy')
    print('KERNEL RESULTS:\n',json.dumps(results, ensure_ascii=False, indent=2))


def run_depth_experiments(train, test, channels, args, device):
    models = {
        '2 conv': dict(depth=2,residual=False),
        '4 conv': dict(depth=4,residual=False),
        '6 conv': dict(depth=6,residual=False),
        '6 conv residual': dict(depth=6,residual=True),
    }
    histories, results = {}, []
    for name, config in models.items():
        torch.manual_seed(args.seed)
        model = DepthCNN(channels, **config)
        history = fit(model, train, test, args.epochs, args.lr, device=device, name='depth/'+name)
        histories[name] = history
        last = history[-1]
        results.append({
            'model': name, 'conv_depth': config['depth'],
            'residual': config['residual'], 'parameters': count_parameters(model),
            'train_accuracy': last['train_accuracy'], 'test_accuracy': last['test_accuracy'],
            'accuracy_gap': last['train_accuracy']-last['test_accuracy'],
            'first_gradient_last_epoch': last['grad_first'],
            'last_gradient_last_epoch': last['grad_last'],
            'train_seconds_total': sum(x['train_seconds'] for x in history),
        })
        first = model.features[0] if not config['residual'] else model.features[0].conv1
        feature_maps(model, test, device, first,
                     ROOT/'plots'/f'depth_{name.replace(" ", "_")}_maps.png',
                     'Feature maps: '+name)
        write_csv(ROOT/'results'/'architecture_analysis'/f'depth_{name.replace(" ", "_")}_history.csv',history)
    write_csv(ROOT/'results'/'architecture_analysis'/'depth_summary.csv',results)
    training_curves(histories, ROOT/'plots'/'depth_curves.png','CNN depth comparison')
    gradient_curves(histories, ROOT/'plots'/'depth_gradients.png','Gradient flow in shallow and deep CNN')
    bar_plot(results,'test_accuracy','model',ROOT/'plots'/'depth_accuracy.png',
             'Depth: test accuracy','Accuracy')
    print('DEPTH RESULTS:\n', json.dumps(results, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['mnist','cifar10','synthetic'], default='mnist')
    parser.add_argument('--part', choices=['all','kernels','depth'], default='all')
    parser.add_argument('--epochs',type=int,default=5)
    parser.add_argument('--batch-size',type=int,default=64)
    parser.add_argument('--lr',type=float,default=0.001)
    parser.add_argument('--train-limit',type=int,default=0)
    parser.add_argument('--test-limit',type=int,default=0)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--quick',action='store_true')
    args = parser.parse_args()
    if args.quick and args.epochs == 5:
        args.epochs = 1
    device = setup(args.seed)
    train, test, channels, _ = get_loaders(args.dataset,args.batch_size,args.train_limit,args.test_limit,args.quick)
    (ROOT/'results'/'architecture_analysis').mkdir(parents=True, exist_ok=True)
    if args.part in ('all','kernels'):
        run_kernel_experiments(train,test,channels,args,device)
    if args.part in ('all','depth'):
        run_depth_experiments(train,test,channels,args,device)


if __name__ == '__main__':
    main()
