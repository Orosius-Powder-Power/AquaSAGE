from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from aquasage.models.aquasage_net import blur, downsample, upsample


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.eps**2))


def ssim_loss(pred: Tensor, target: Tensor) -> Tensor:
    c1 = 0.01**2
    c2 = 0.03**2
    mu_x = F.avg_pool2d(pred, 3, 1, 1)
    mu_y = F.avg_pool2d(target, 3, 1, 1)
    sigma_x = F.avg_pool2d(pred * pred, 3, 1, 1) - mu_x**2
    sigma_y = F.avg_pool2d(target * target, 3, 1, 1) - mu_y**2
    sigma_xy = F.avg_pool2d(pred * target, 3, 1, 1) - mu_x * mu_y
    ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2) + 1e-6
    )
    return torch.clamp((1.0 - ssim.mean()) / 2.0, 0.0, 1.0)


def sobel_edges(x: Tensor) -> Tensor:
    gx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    gy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    gx = gx.repeat(x.shape[1], 1, 1, 1)
    gy = gy.repeat(x.shape[1], 1, 1, 1)
    ex = F.conv2d(x, gx, padding=1, groups=x.shape[1])
    ey = F.conv2d(x, gy, padding=1, groups=x.shape[1])
    return torch.sqrt(ex**2 + ey**2 + 1e-6)


def laplacian_loss(pred: Tensor, target: Tensor, levels: int = 3) -> Tensor:
    loss = pred.new_tensor(0.0)
    p = pred
    t = target
    for _ in range(levels):
        p_down = downsample(p)
        t_down = downsample(t)
        p_lap = p - upsample(p_down, p.shape[-2:])
        t_lap = t - upsample(t_down, t.shape[-2:])
        loss = loss + F.l1_loss(p_lap, t_lap)
        p, t = p_down, t_down
    return loss / levels


def color_constancy_loss(pred: Tensor, target: Tensor) -> Tensor:
    pred_mean = pred.mean(dim=(2, 3))
    target_mean = target.mean(dim=(2, 3))
    pred_sat = pred.std(dim=1).mean(dim=(1, 2))
    target_sat = target.std(dim=1).mean(dim=(1, 2))
    return F.l1_loss(pred_mean, target_mean) + F.l1_loss(pred_sat, target_sat)


class AquaSAGELoss(nn.Module):
    def __init__(self, weights: Dict[str, float] | None = None):
        super().__init__()
        self.weights = weights or {"l1": 1.0, "ssim": 0.25, "laplacian": 0.25, "edge": 0.15, "color": 0.1}
        self.charbonnier = CharbonnierLoss()

    def forward(self, pred: Tensor, target: Tensor) -> tuple[Tensor, Dict[str, float]]:
        parts = {
            "l1": self.charbonnier(pred, target),
            "ssim": ssim_loss(pred, target),
            "laplacian": laplacian_loss(pred, target),
            "edge": F.l1_loss(sobel_edges(pred), sobel_edges(target)),
            "color": color_constancy_loss(pred, target),
        }
        total = sum(parts[name] * float(self.weights.get(name, 0.0)) for name in parts)
        return total, {name: float(value.detach().cpu()) for name, value in parts.items()}
