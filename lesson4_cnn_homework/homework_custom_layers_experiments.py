"""Задание 3.1: кастомные слои; 3.2: Basic/Bottleneck/Wide Residual."""
import argparse
import json
import torch
from models.cnn_models import BlockComparisonCNN
from models.custom_layers import CustomLayersCNN
from utils.training_utils import ROOT, setup, get_loaders, fit, count_parameters
from utils.visualization_utils import write_csv, training_curves, gradient_curves, bar_plot


def run_custom_experiments(train,test,channels,args,device):
    modes = ('standard','gated_conv','attention','swish','mixed_pool','all_custom')
    histories, summaries = {}, []
    for name in modes:
        torch.manual_seed(args.seed)
        model = CustomLayersCNN(channels, mode=name)
        history = fit(model, train,test,args.epochs,args.lr,device=device,name='custom/'+name)
        histories[name] = history
        last = history[-1]
        summaries.append({
            'layer_type': name, 'parameters': count_parameters(model),
            'train_accuracy':last['train_accuracy'], 'test_accuracy':last['test_accuracy'],
            'train_seconds_total':sum(x['train_seconds'] for x in history),
            'final_test_loss':last['test_loss']})
        write_csv(ROOT/'results'/'custom_layers'/f'{name}_history.csv',history)
    write_csv(ROOT/'results'/'custom_layers'/'summary.csv',summaries)
    training_curves(histories,ROOT/'plots'/'custom_layers_curves.png','Custom layers vs standard')
    bar_plot(summaries,'test_accuracy','layer_type',ROOT/'plots'/'custom_layers_accuracy.png',
             'Custom layers: test accuracy','Accuracy')
    print('CUSTOM LAYERS:\n',json.dumps(summaries,ensure_ascii=False,indent=2))


def run_residual_experiments(train,test,channels,args,device):
    histories,summaries={},[]
    for block in ('basic','bottleneck','wide'):
        torch.manual_seed(args.seed)
        model = BlockComparisonCNN(channels,block=block)
        history=fit(model,train,test,args.epochs,args.lr,device=device,name='residual/'+block)
        histories[block] = history
        last=history[-1]
        summaries.append({
            'residual_block':block, 'parameters':count_parameters(model),
            'train_accuracy':last['train_accuracy'], 'test_accuracy':last['test_accuracy'],
            'train_seconds_total':sum(x['train_seconds'] for x in history),
            'train_loss_std':float(torch.tensor([h['train_loss'] for h in history]).std(unbiased=False)),
            'first_gradient_last_epoch':last['grad_first'], 'last_gradient_last_epoch':last['grad_last'],
        })
        write_csv(ROOT/'results'/'residual_blocks'/f'{block}_history.csv',history)
    write_csv(ROOT/'results'/'residual_blocks'/'summary.csv',summaries)
    training_curves(histories, ROOT/'plots'/'residual_blocks_curves.png','Residual block comparison')
    gradient_curves(histories, ROOT/'plots'/'residual_blocks_gradients.png','Gradient flow in Residual blocks')
    bar_plot(summaries,'test_accuracy','residual_block',ROOT/'plots'/'residual_blocks_accuracy.png',
             'Residual blocks: test accuracy','Accuracy')
    print('RESIDUAL BLOCKS:\n',json.dumps(summaries,ensure_ascii=False,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['mnist','cifar10','synthetic'],default='mnist')
    p.add_argument('--part',choices=['all','custom','residual'],default='all')
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--train-limit',type=int,default=0)
    p.add_argument('--test-limit',type=int,default=0)
    p.add_argument('--quick',action='store_true')
    args=p.parse_args()
    if args.quick and args.epochs==5:
        args.epochs=1
    device=setup(args.seed)
    train,test,channels,_=get_loaders(args.dataset,args.batch_size,args.train_limit,args.test_limit,args.quick)
    (ROOT/'results'/'custom_layers').mkdir(parents=True,exist_ok=True)
    (ROOT/'results'/'residual_blocks').mkdir(parents=True,exist_ok=True)
    if args.part in ('all','custom'):
        run_custom_experiments(train,test,channels,args,device)
    if args.part in ('all','residual'):
        run_residual_experiments(train,test,channels,args,device)


if __name__=='__main__':
    main()
