"""Полносвязные классификаторы для MNIST и CIFAR-10."""
import torch
from torch import nn


class FCClassifier(nn.Module):
    """Сеть из нескольких Linear + ReLU и выходного слоя на 10 классов."""
    def __init__(self, channels=1, image_size=28, hidden=(256, 128, 64), classes=10):
        super().__init__()
        features = channels * image_size * image_size
        layers = [nn.Flatten()]
        for width in hidden:
            layers.extend([nn.Linear(features, width), nn.ReLU()])
            features = width
        layers.append(nn.Linear(features, classes))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)
