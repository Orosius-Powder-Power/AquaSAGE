import torch

from aquasage.models.aquasage_net import LaplacianPyramidFusion


def test_laplacian_fusion_handles_odd_sizes():
    fusion = LaplacianPyramidFusion(levels=3)
    features = [torch.rand(1, 8, 33, 41), torch.rand(1, 8, 33, 41), torch.rand(1, 8, 33, 41)]
    output = fusion(features)
    assert output.shape == features[0].shape
