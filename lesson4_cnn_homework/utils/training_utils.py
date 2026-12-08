"""Общие загрузка данных, обучение, метрики, таймер и отслеживание градиентов."""
import logging
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

LOG = logging.getLogger('lesson4')
ROOT = Path(__file__).resolve().parents[1]


def setup(seed=42):
    for path in ('results', 'plots', 'checkpoints'):
        (ROOT / path).mkdir(exist_ok=True, parents=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s', datefmt='%H:%M:%S')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Deterministic on CPU; CUDA performance may depend on hardware/versions.
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def get_loaders(dataset='mnist', batch_size=64, train_limit=0, test_limit=0, quick=False):
    """Real MNIST/CIFAR10; synthetic — для проверки без сети, не для научных выводов."""
    if dataset not in ('mnist', 'cifar10', 'synthetic'):
        raise ValueError(dataset)
    channels, size = (3, 32) if dataset == 'cifar10' else (1, 28)
    if dataset == 'synthetic':
        g = torch.Generator().manual_seed(42)
        n_train, n_test = (96, 48) if quick else (512, 128)
        xtrain = torch.randn(n_train, channels, size, size, generator=g)
        xval = torch.randn(n_test, channels, size, size, generator=g)
        # Labels correlated with image statistics for smoke-test only
        ytrain = ((xtrain.mean(dim=(1,2,3)) > 0).long() * 3)
        yval = ((xval.mean(dim=(1,2,3)) > 0).long() * 3)
        train = TensorDataset(xtrain, ytrain)
        test = TensorDataset(xval, yval)
    else:
        from torchvision import datasets, transforms
        if dataset == 'mnist':
            transform = transforms.Compose([transforms.ToTensor(),
                                            transforms.Normalize((0.1307,), (0.3081,))])
            dataset_type = datasets.MNIST
        else:
            transform = transforms.Compose([transforms.ToTensor(),
                                            transforms.Normalize((0.4914,0.4822,0.4465),
                                                                 (0.247,0.243,0.261))])
            dataset_type = datasets.CIFAR10
        # Only train loader is shuffled; official test set is held out.
        base = ROOT / 'data'
        train = dataset_type(root=base, train=True, download=True, transform=transform)
        test = dataset_type(root=base, train=False, download=True, transform=transform)
        if quick:
            train_limit = train_limit or 512
            test_limit = test_limit or 256
    if train_limit:
        train = Subset(train, list(range(min(train_limit, len(train)))))
    if test_limit:
        test = Subset(test, list(range(min(test_limit, len(test)))))
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader, channels, size


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def measure(model, loader, criterion, device, optimizer=None, capture_gradients=False):
    training = optimizer is not None
    model.train(training)
    total, correct, total_loss = 0, 0, 0.0
    gradient_first, gradient_last = [], []
    # Linear/Conv layers only, for gradient flow comparison.
    modules = [m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                if capture_gradients and modules:
                    first = modules[0].weight.grad
                    last = modules[-1].weight.grad
                    if first is not None:
                        gradient_first.append(float(first.norm().item()))
                    if last is not None:
                        gradient_last.append(float(last.norm().item()))
                optimizer.step()
            b = y.size(0)
            total += b
            total_loss += float(loss.item()) * b
            correct += int((logits.argmax(1) == y).sum().item())
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    return {
        'loss': total_loss / max(total, 1), 'acc': correct / max(total, 1),
        'seconds': elapsed,
        'grad_first': float(np.mean(gradient_first)) if gradient_first else None,
        'grad_last': float(np.mean(gradient_last)) if gradient_last else None,
    }


def fit(model, train_loader, test_loader, epochs=5, lr=.001, weight_decay=0, device=None, name='model'):
    """Обучение с одинаковым Adam и CrossEntropy для честного сравнения."""
    device = device or torch.device('cpu')
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    records = []
    for epoch in range(1, epochs + 1):
        train = measure(model, train_loader, criterion, device, optimizer, capture_gradients=True)
        test = measure(model, test_loader, criterion, device)
        record = {
            'epoch': epoch, 'train_loss': train['loss'], 'test_loss': test['loss'],
            'train_accuracy': train['acc'], 'test_accuracy': test['acc'],
            'train_seconds': train['seconds'], 'test_seconds': test['seconds'],
            'grad_first': train['grad_first'], 'grad_last': train['grad_last']}
        records.append(record)
        LOG.info('%s epoch %d/%d train=%.3f test=%.3f loss=%.3f / %.3f time=%.1fs',
                 name, epoch, epochs, train['acc'], test['acc'],
                 train['loss'], test['loss'], train['seconds'])
    return records


def inference_time(model, loader, device):
    """Время инференса на ВСЕЙ тестовой выборке (не среднее за 1 фото)."""
    model.eval()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    n = 0
    with torch.no_grad():
        for x, _ in loader:
            logits = model(x.to(device))
            n += int(logits.size(0))
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return (time.perf_counter() - start), n
