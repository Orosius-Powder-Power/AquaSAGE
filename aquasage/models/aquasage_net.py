from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class AquaSAGEConfig:
    channels: int = 48
    stages: int = 4
    pyramid_levels: int = 3
    attention_heads: int = 4
    window_size: int = 8
    ssm_backend: str = "mamba"
    require_mamba: bool = False


def _num_groups(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBNAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, groups: int = 1):
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, groups=groups, bias=False),
            nn.GroupNorm(_num_groups(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class MultiScaleCNNBranch(nn.Module):
    """Local texture branch with multi-scale depthwise kernels and dilation."""

    def __init__(self, channels: int):
        super().__init__()
        self.k3 = ConvBNAct(channels, channels, 3, groups=channels)
        self.k5 = ConvBNAct(channels, channels, 5, groups=channels)
        self.k7 = ConvBNAct(channels, channels, 7, groups=channels)
        self.dilated = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=channels, bias=False),
            nn.GroupNorm(_num_groups(channels), channels),
            nn.GELU(),
        )
        self.project = ConvBNAct(channels * 4, channels, 1)             # 1*1 Conv

    def forward(self, x: Tensor) -> Tensor:
        return self.project(torch.cat([self.k3(x), self.k5(x), self.k7(x), self.dilated(x)], dim=1))


class DirectionalSSMBranch(nn.Module):
    """Pure PyTorch four-direction gated scan fallback for non-CUDA or offline inference."""

    def __init__(self, channels: int):
        super().__init__()
        self.pre = ConvBNAct(channels, channels, 3, groups=channels)
        self.gate = nn.Conv2d(channels, channels, 1)
        self.mix = ConvBNAct(channels * 4, channels, 1)
        self.out = ConvBNAct(channels, channels, 3)

    @staticmethod
    def _scan_width(x: Tensor, gate: Tensor) -> Tensor:
        weighted = x * gate
        norm = gate.cumsum(dim=3).clamp_min(1e-4)
        return weighted.cumsum(dim=3) / norm

    @staticmethod
    def _scan_height(x: Tensor, gate: Tensor) -> Tensor:
        weighted = x * gate
        norm = gate.cumsum(dim=2).clamp_min(1e-4)
        return weighted.cumsum(dim=2) / norm

    def forward(self, x: Tensor) -> Tensor:
        feat = self.pre(x)
        gate = torch.sigmoid(self.gate(feat))
        left = self._scan_width(feat, gate)
        right = torch.flip(self._scan_width(torch.flip(feat, [3]), torch.flip(gate, [3])), [3])
        top = self._scan_height(feat, gate)
        bottom = torch.flip(self._scan_height(torch.flip(feat, [2]), torch.flip(gate, [2])), [2])
        return self.out(self.mix(torch.cat([left, right, top, bottom], dim=1)))


class MambaSSMBranch(nn.Module):
    """Four-route selective state-space branch following the SS2D/VMamba idea."""

    def __init__(self, channels: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, require_mamba: bool = False):
        super().__init__()
        try:
            from mamba_ssm import Mamba
        except Exception as exc:
            if require_mamba:
                raise ImportError(
                    "AquaSAGE is configured with ssm_backend='mamba'. Install the GPU SSM stack with "
                    "`pip install mamba-ssm causal-conv1d` in the training environment."
                ) from exc
            self.fallback = DirectionalSSMBranch(channels)
            self.using_fallback = True
            return

        self.using_fallback = False
        self.row_forward = Mamba(d_model=channels, d_state=d_state, d_conv=d_conv, expand=expand)
        self.row_backward = Mamba(d_model=channels, d_state=d_state, d_conv=d_conv, expand=expand)
        self.col_forward = Mamba(d_model=channels, d_state=d_state, d_conv=d_conv, expand=expand)
        self.col_backward = Mamba(d_model=channels, d_state=d_state, d_conv=d_conv, expand=expand)
        self.norm = nn.LayerNorm(channels)
        self.project = ConvBNAct(channels * 4, channels, 1)
        self.local = ConvBNAct(channels, channels, 3, groups=channels)

    def forward(self, x: Tensor) -> Tensor:
        if getattr(self, "using_fallback", False):
            return self.fallback(x)

        b, c, h, w = x.shape
        rows = x.permute(0, 2, 3, 1).reshape(b * h, w, c)
        cols = x.permute(0, 3, 2, 1).reshape(b * w, h, c)

        row_f = self.row_forward(self.norm(rows)).reshape(b, h, w, c).permute(0, 3, 1, 2)
        row_b = torch.flip(self.row_backward(self.norm(torch.flip(rows, [1]))), [1])
        row_b = row_b.reshape(b, h, w, c).permute(0, 3, 1, 2)

        col_f = self.col_forward(self.norm(cols)).reshape(b, w, h, c).permute(0, 3, 2, 1)
        col_b = torch.flip(self.col_backward(self.norm(torch.flip(cols, [1]))), [1])
        col_b = col_b.reshape(b, w, h, c).permute(0, 3, 2, 1)

        return self.local(self.project(torch.cat([row_f, row_b, col_f, col_b], dim=1)))


class ChannelMLPBranch(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.channel_mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )
        self.project = ConvBNAct(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.project(x * self.channel_mlp(x))


class WindowMSABranch(nn.Module):
    def __init__(self, channels: int, heads: int = 4, window_size: int = 8):
        super().__init__()
        self.channels = channels
        self.window_size = window_size
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.project = ConvBNAct(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        ws = self.window_size
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        xp = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect") if pad_h or pad_w else x
        hp, wp = xp.shape[-2:]
        windows = xp.unfold(2, ws, ws).unfold(3, ws, ws)
        windows = windows.contiguous().permute(0, 2, 3, 4, 5, 1).reshape(-1, ws * ws, c)
        windows = self.norm(windows)
        attended, _ = self.attn(windows, windows, windows, need_weights=False)
        attended = attended.reshape(b, hp // ws, wp // ws, ws, ws, c)
        attended = attended.permute(0, 5, 1, 3, 2, 4).reshape(b, c, hp, wp)
        attended = attended[:, :, :h, :w]
        return self.project(attended)


class SaliencyFeatureSelector(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        hidden = max(in_channels // 4, 16)
        self.weight_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, in_channels, 1),
            nn.Sigmoid(),
        )
        self.project = ConvBNAct(in_channels, out_channels, 1)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        weights = self.weight_net(x)
        selected = self.project(x * weights)
        saliency = torch.sigmoid((x * weights).mean(dim=1, keepdim=True))
        return selected, saliency


class VisualFeatureExtractionBlock(nn.Module):
    def __init__(self, channels: int, heads: int, window_size: int, ssm_backend: str, require_mamba: bool):
        super().__init__()
        self.cnn = MultiScaleCNNBranch(channels)
        if ssm_backend == "mamba":
            self.ssm = MambaSSMBranch(channels, require_mamba=require_mamba)
        elif ssm_backend == "directional":
            self.ssm = DirectionalSSMBranch(channels)
        else:
            raise ValueError(f"Unsupported ssm_backend: {ssm_backend}")
        self.mlp = ChannelMLPBranch(channels)
        self.msa = WindowMSABranch(channels, heads=heads, window_size=window_size)
        self.selector = SaliencyFeatureSelector(channels * 4, channels)
        self.refine = nn.Sequential(ConvBNAct(channels, channels, 3), nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        multi = torch.cat([self.cnn(x), self.ssm(x), self.mlp(x), self.msa(x)], dim=1)
        selected, saliency = self.selector(multi)
        return self.refine(selected), saliency


def _gaussian_kernel(channels: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    kernel_1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device, dtype=dtype)
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    kernel_2d = kernel_2d / kernel_2d.sum()
    return kernel_2d.view(1, 1, 5, 5).repeat(channels, 1, 1, 1)


def blur(x: Tensor) -> Tensor:
    kernel = _gaussian_kernel(x.shape[1], x.device, x.dtype)
    return F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), kernel, groups=x.shape[1])


def downsample(x: Tensor) -> Tensor:
    return blur(x)[:, :, ::2, ::2]


def upsample(x: Tensor, size: Tuple[int, int]) -> Tensor:
    return blur(F.interpolate(x, size=size, mode="bilinear", align_corners=False))


class LaplacianPyramidFusion(nn.Module):
    def __init__(self, levels: int = 3):
        super().__init__()
        self.levels = levels

    def decompose(self, x: Tensor) -> List[Tensor]:
        gaussian = [x]
        current = x
        for _ in range(self.levels):
            current = downsample(current)
            gaussian.append(current)
        laplacian: List[Tensor] = []
        for idx in range(self.levels):
            up = upsample(gaussian[idx + 1], gaussian[idx].shape[-2:])
            laplacian.append(gaussian[idx] - up)
        laplacian.append(gaussian[-1])
        return laplacian

    def forward(self, features: List[Tensor]) -> Tensor:
        pyramids = [self.decompose(feat) for feat in features]
        fused = [torch.stack([p[level] for p in pyramids], dim=0).mean(dim=0) for level in range(self.levels + 1)]
        current = fused[-1]
        for level in range(self.levels - 1, -1, -1):
            current = fused[level] + upsample(current, fused[level].shape[-2:])
        return current


class AquaSAGENet(nn.Module):
    """Saliency-guided underwater image enhancer following the project method document."""

    def __init__(self, config: AquaSAGEConfig | None = None):
        super().__init__()
        self.config = config or AquaSAGEConfig()
        c = self.config.channels
        self.stem = nn.Sequential(ConvBNAct(3, c, 3), ConvBNAct(c, c, 3))
        self.blocks = nn.ModuleList(
            [
                VisualFeatureExtractionBlock(
                    c,
                    self.config.attention_heads,
                    self.config.window_size,
                    self.config.ssm_backend,
                    self.config.require_mamba,
                )
                for _ in range(self.config.stages)
            ]
        )
        self.fusion = LaplacianPyramidFusion(self.config.pyramid_levels)
        self.decoder = nn.Sequential(ConvBNAct(c, c, 3), nn.Conv2d(c, 3, 3, padding=1), nn.Sigmoid())

    def forward(self, x: Tensor, return_saliency: bool = False):
        base = self.stem(x)
        current = base
        stage_features: List[Tensor] = []
        saliencies: List[Tensor] = []
        for block in self.blocks:
            current, saliency = block(current)
            stage_features.append(current)
            saliencies.append(saliency)
        fused = self.fusion(stage_features)
        enhanced = self.decoder(fused)
        if return_saliency:
            saliency_map = torch.stack(saliencies, dim=0).mean(dim=0)
            return enhanced, saliency_map
        return enhanced


def build_model_from_dict(config: dict | None = None) -> AquaSAGENet:
    config = config or {}
    allowed = set(AquaSAGEConfig.__dataclass_fields__.keys())
    return AquaSAGENet(AquaSAGEConfig(**{k: v for k, v in config.items() if k in allowed}))
