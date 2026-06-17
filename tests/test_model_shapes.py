import torch

from aquasage.models import AquaSAGEConfig, AquaSAGENet


def test_model_cpu_forward_and_saliency_shape():
    model = AquaSAGENet(AquaSAGEConfig(channels=16, stages=2, pyramid_levels=2, attention_heads=4, window_size=4))
    x = torch.rand(1, 3, 31, 37)
    y, sal = model(x, return_saliency=True)
    assert y.shape == x.shape
    assert sal.shape == (1, 1, 31, 37)
    assert torch.all(y >= 0) and torch.all(y <= 1)
    assert torch.all(sal >= 0) and torch.all(sal <= 1)
