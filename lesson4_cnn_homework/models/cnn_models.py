"""CNN, ядра и остаточные блоки для экспериментов урока 4."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """Две свёртки и классификатор, работает с 28x28 и 32x32."""
    def __init__(self, in_channels=1, classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
                                  nn.Linear(64 * 4 * 4, 128), nn.ReLU(),
                                  nn.Dropout(.25), nn.Linear(128, classes))

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        return self.head(x)


class BasicResidualBlock(nn.Module):
    """Два Conv2d и shortcut: y = ReLU(F(x) + shortcut(x))."""
    def __init__(self, in_channels, out_channels, stride=1, batchnorm=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=not batchnorm)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=not batchnorm)
        self.bn1 = nn.BatchNorm2d(out_channels) if batchnorm else nn.Identity()
        self.bn2 = nn.BatchNorm2d(out_channels) if batchnorm else nn.Identity()
        self.shortcut = (nn.Identity() if stride == 1 and in_channels == out_channels else
                         nn.Conv2d(in_channels, out_channels, 1, stride, bias=False))

    def forward(self, x):
        residual = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu(residual + self.shortcut(x))


class BottleneckResidualBlock(nn.Module):
    """Узкий 1x1 -> 3x3 -> 1x1 residual блок."""
    def __init__(self, channels, hidden=None):
        super().__init__()
        hidden = hidden or max(4, channels // 4)
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(),
            nn.Conv2d(hidden, channels, 1, bias=False), nn.BatchNorm2d(channels))

    def forward(self, x):
        return F.relu(x + self.net(x))


class WideResidualBlock(nn.Module):
    """Residual блок с расширенным внутренним числом каналов."""
    def __init__(self, channels, width_factor=2):
        super().__init__()
        hidden = channels * width_factor
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, 3, padding=1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(),
            nn.Conv2d(hidden, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels))

    def forward(self, x):
        return F.relu(x + self.net(x))


class ResidualCNN(nn.Module):
    """CNN с несколькими ResidualBlock; возможна дополнительная регуляризация."""
    def __init__(self, in_channels=1, classes=10, regularized=False):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, 32, 3, padding=1)
        self.blocks = nn.Sequential(
            BasicResidualBlock(32, 32, batchnorm=regularized),
            BasicResidualBlock(32, 64, stride=2, batchnorm=regularized),
            BasicResidualBlock(64, 64, batchnorm=regularized),
        )
        self.dropout = nn.Dropout2d(.25) if regularized else nn.Identity()
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(64*4*4, classes))

    def forward(self, x):
        x = F.relu(self.stem(x))
        x = self.dropout(self.blocks(x))
        return self.head(x)


class SharedBudgetConv(nn.Module):
    """Свёртка с одинаковым числом ВЕСОВ для разных эффективных ядер.

    Обучаемое базовое ядро 7x7 преобразуется через adaptive_avg_pool2d
    в 1x1/3x3/5x5/7x7. Все 49 коэффициентов участвуют в обучении.
    Поэтому сравнение вариантов сохраняет ТОЧНО одинаковое число параметров.
    Это контролируемый эксперимент, а не обычный Conv2d(k) со своим k*k.
    """
    def __init__(self, in_channels, out_channels, kernel='3x3'):
        super().__init__()
        if kernel not in ('3x3', '5x5', '7x7', '1x1+3x3'):
            raise ValueError(kernel)
        self.kernel = kernel
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, 7, 7))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def _filter(self, x, size):
        weight = F.adaptive_avg_pool2d(
            self.weight.reshape(-1, 1, 7, 7), (size, size)
        ).reshape(self.weight.shape[:2] + (size, size))
        return F.conv2d(x, weight, self.bias, padding=size // 2)

    def forward(self, x):
        if self.kernel == '1x1+3x3':
            return 0.5 * (self._filter(x, 1) + self._filter(x, 3))
        return self._filter(x, int(self.kernel[0]))


class KernelComparisonCNN(nn.Module):
    """Одинаковые параметры, различается эффективное ядро свёртки."""
    def __init__(self, in_channels=1, classes=10, kernel='3x3'):
        super().__init__()
        self.conv1 = SharedBudgetConv(in_channels, 16, kernel)
        self.conv2 = SharedBudgetConv(16, 32, kernel)
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
                                  nn.Linear(32 * 4 * 4, classes))

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        return self.head(x)


class DepthCNN(nn.Module):
    """2, 4 или 6 свёрток; вариант residual использует три BasicResidualBlock."""
    def __init__(self, in_channels=1, classes=10, depth=2, residual=False):
        super().__init__()
        if depth not in (2, 4, 6):
            raise ValueError('depth must be 2, 4 or 6')
        self.stem = nn.Conv2d(in_channels, 32, 1)
        self.residual = residual
        if residual:
            self.features = nn.Sequential(*(BasicResidualBlock(32, 32) for _ in range(depth // 2)))
        else:
            self.features = nn.Sequential(*[
                layer
                for _ in range(depth)
                for layer in (nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())
            ])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(32*4*4, classes))

    def forward(self, x):
        x = F.relu(self.stem(x))
        x = self.features(x)
        return self.head(x)


class BlockComparisonCNN(nn.Module):
    """Одинаковый классификатор; сменяем только тип ResidualBlock."""
    def __init__(self, in_channels=1, classes=10, block='basic'):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, 32, 3, padding=1)
        builders = {
            'basic': lambda: BasicResidualBlock(32, 32),
            'bottleneck': lambda: BottleneckResidualBlock(32),
            'wide': lambda: WideResidualBlock(32, 2),
        }
        if block not in builders:
            raise ValueError(block)
        self.blocks = nn.Sequential(builders[block](), builders[block]())
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(32*4*4, classes))

    def forward(self, x):
        return self.head(self.blocks(F.relu(self.stem(x))))
