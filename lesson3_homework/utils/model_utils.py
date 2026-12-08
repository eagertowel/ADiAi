"""Построение моделей на основе FullyConnectedModel из материалов урока 3."""

import torch
from torch import nn

from models import FullyConnectedModel


def build_model(input_size: int, num_classes: int, hidden_sizes=(),
                dropout: float = 0.0, batch_norm: bool = False,
                momentum: float = 0.1) -> nn.Module:
    """Создаёт полносвязную модель из JSON-подобного описания слоёв.

    Число линейных слоёв = len(hidden_sizes) + 1 (выходной классификатор).
    """
    if input_size <= 0 or num_classes < 2:
        raise ValueError("input_size > 0 и num_classes >= 2 обязательны")
    if not 0 <= dropout < 1:
        raise ValueError("dropout должен лежать в [0, 1)")
    if not 0 < momentum <= 1:
        raise ValueError("momentum должен лежать в (0, 1]")
    layers = []
    for size in hidden_sizes:
        if int(size) <= 0:
            raise ValueError("Размеры скрытых слоёв должны быть положительными")
        layers.append({"type": "linear", "size": int(size)})
        if batch_norm:
            layers.append({"type": "batch_norm"})
        layers.append({"type": "relu"})
        if dropout > 0:
            layers.append({"type": "dropout", "rate": dropout})
    model = FullyConnectedModel(
        input_size=input_size, num_classes=num_classes, layers=layers
    )
    for module in model.modules():
        if isinstance(module, nn.BatchNorm1d):
            module.momentum = momentum
    return model


def count_parameters(model: nn.Module) -> int:
    """Количество обучаемых параметров нейросети."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def linear_layers(model: nn.Module):
    """Список (имя, линейный слой) в порядке прямого прохода."""
    return [(name, layer) for name, layer in model.named_modules()
            if isinstance(layer, nn.Linear)]


def layer_weight_stats(model: nn.Module) -> dict:
    """Статистика весов по слоям для анализа регуляризации."""
    output = {}
    with torch.no_grad():
        for index, (_, layer) in enumerate(linear_layers(model), start=1):
            weights = layer.weight.detach().float().cpu()
            output[f"linear_{index}"] = {
                "weight_mean": float(weights.mean()),
                "weight_std": float(weights.std(unbiased=False)),
                "weight_norm": float(torch.linalg.vector_norm(weights)),
            }
    return output


def set_dropout_rates(model: nn.Module, p: float, decreasing_by_layer=False):
    """Обновляет p у nn.Dropout во время обучения (адаптивная регуляризация)."""
    if not 0 <= p < 1:
        raise ValueError("Неверная вероятность Dropout")
    dropouts = [module for module in model.modules() if isinstance(module, nn.Dropout)]
    for i, layer in enumerate(dropouts):
        factor = (0.75 ** i) if decreasing_by_layer else 1.0
        layer.p = p * factor
    return [layer.p for layer in dropouts]
