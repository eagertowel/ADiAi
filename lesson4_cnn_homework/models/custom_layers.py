"""Кастомные PyTorch-слои: forward авторский, backward через autograd."""
import torch
from torch import nn
import torch.nn.functional as F


class GatedConv2d(nn.Module):
    """Свёртка с обучаемым коэффициентом усиления каждого выходного канала."""
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.gate = nn.Parameter(torch.zeros(1, out_channels, 1, 1))

    def forward(self, x):
        return self.conv(x) * (2.0 * torch.sigmoid(self.gate))


class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation: внимание по каналам."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        weights = F.adaptive_avg_pool2d(x, 1)
        weights = torch.sigmoid(self.fc2(F.relu(self.fc1(weights))))
        return x * weights


class _SwishFunction(torch.autograd.Function):
    """Явный forward и backward для кастомной функции активации."""
    @staticmethod
    def forward(ctx, x, beta):
        s = torch.sigmoid(beta * x)
        ctx.save_for_backward(x, beta, s)
        return x * s

    @staticmethod
    def backward(ctx, grad_output):
        x, beta, s = ctx.saved_tensors
        grad_x = grad_output * (s + beta * x * s * (1 - s))
        grad_beta = (grad_output * x.square() * s * (1 - s)).sum().reshape_as(beta)
        return grad_x, grad_beta


class LearnableSwish(nn.Module):
    """Swish(x)=x*sigmoid(beta*x), явный backward и обучаемый beta."""
    def __init__(self):
        super().__init__()
        self.beta = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        return _SwishFunction.apply(x, self.beta)


class MixedPool2d(nn.Module):
    """Обучаемая смесь MaxPool и AvgPool одинакового размера."""
    def __init__(self, kernel_size=2):
        super().__init__()
        self.kernel_size = kernel_size
        self.logit = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        alpha = torch.sigmoid(self.logit)
        return (alpha * F.max_pool2d(x, self.kernel_size)
                + (1-alpha) * F.avg_pool2d(x, self.kernel_size))


class CustomLayersCNN(nn.Module):
    """Базовый классификатор с заменой одного вида слоя."""
    def __init__(self, in_channels=1, classes=10, mode='standard'):
        super().__init__()
        modes = ('standard', 'gated_conv', 'attention', 'swish', 'mixed_pool', 'all_custom')
        if mode not in modes:
            raise ValueError(mode)
        self.mode = mode
        self.conv1 = (GatedConv2d(in_channels, 24) if mode in ('gated_conv','all_custom')
                      else nn.Conv2d(in_channels, 24, 3, padding=1))
        self.conv2 = nn.Conv2d(24, 48, 3, padding=1)
        self.attention = (ChannelAttention(48) if mode in ('attention','all_custom')
                          else nn.Identity())
        self.activation = LearnableSwish() if mode in ('swish','all_custom') else nn.ReLU()
        self.pool = MixedPool2d(2) if mode in ('mixed_pool','all_custom') else nn.MaxPool2d(2)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d((4,4)), nn.Flatten(), nn.Linear(48*4*4,classes))

    def forward(self, x):
        x = self.pool(self.activation(self.conv1(x)))
        x = self.pool(self.activation(self.conv2(x)))
        return self.head(self.attention(x))
