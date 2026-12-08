"""Unit-тесты моделей, кастомных слоёв и обратного распространения."""
import unittest
import torch
from models.fc_models import FCClassifier
from models.cnn_models import (SimpleCNN, ResidualCNN, KernelComparisonCNN,
                               DepthCNN, BlockComparisonCNN, BasicResidualBlock)
from models.custom_layers import (GatedConv2d, ChannelAttention, LearnableSwish,
                                  MixedPool2d, CustomLayersCNN)


class TestLesson4(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x = torch.randn(2, 1, 28, 28)

    def test_fc(self):
        self.assertEqual(FCClassifier()(self.x).shape, (2, 10))

    def test_cnn(self):
        self.assertEqual(SimpleCNN()(self.x).shape, (2, 10))
        self.assertEqual(ResidualCNN()(self.x).shape, (2, 10))

    def test_kernel_equal_parameters_and_gradient(self):
        variants = [KernelComparisonCNN(kernel=k) for k in ('3x3','5x5','7x7','1x1+3x3')]
        counts = [sum(p.numel() for p in m.parameters()) for m in variants]
        self.assertEqual(len(set(counts)), 1)
        for m in variants:
            m(self.x).sum().backward()
            self.assertIsNotNone(m.conv1.weight.grad)
            self.assertTrue(torch.isfinite(m.conv1.weight.grad).all().item())

    def test_depth(self):
        for depth in (2,4,6):
            m = DepthCNN(depth=depth)
            self.assertEqual(m(self.x).shape, (2,10))
        self.assertEqual(DepthCNN(depth=6,residual=True)(self.x).shape, (2,10))

    def test_basic_residual_identity_shape(self):
        block = BasicResidualBlock(8,8)
        x = torch.randn(2,8,8,8,requires_grad=True)
        block(x).sum().backward()
        self.assertIsNotNone(x.grad)

    def test_custom_forward_backward(self):
        layers = [GatedConv2d(1,4), ChannelAttention(4), LearnableSwish(), MixedPool2d()]
        x = torch.randn(2,4,8,8,requires_grad=True)
        for layer in layers:
            layer_input = torch.randn(2,1,8,8,requires_grad=True) if isinstance(layer,GatedConv2d) else x.clone().detach().requires_grad_(True)
            output = layer(layer_input)
            output.sum().backward()
            self.assertIsNotNone(layer_input.grad)
            self.assertTrue(torch.isfinite(layer_input.grad).all().item())
            for p in layer.parameters():
                self.assertIsNotNone(p.grad)

    def test_swish_gradcheck(self):
        from models.custom_layers import _SwishFunction
        x = torch.randn(2, 3, dtype=torch.double, requires_grad=True)
        beta = torch.tensor(1.2, dtype=torch.double, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(_SwishFunction.apply, (x, beta)))

    def test_custom_models(self):
        for mode in ('standard','gated_conv','attention','swish','mixed_pool','all_custom'):
            self.assertEqual(CustomLayersCNN(mode=mode)(self.x).shape,(2,10))

    def test_residual_types(self):
        for name in ('basic','bottleneck','wide'):
            m=BlockComparisonCNN(block=name)
            self.assertEqual(m(self.x).shape,(2,10))
            m(self.x).sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))


if __name__ == '__main__':
    unittest.main()
