from __future__ import annotations

import math
from typing import Dict

import numpy as np


def _rgb_to_gray(image: np.ndarray) -> np.ndarray:
    return 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]


def _rgb_to_lab(image: np.ndarray) -> np.ndarray:
    try:
        import cv2

        lab = cv2.cvtColor((np.clip(image, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
        lab = lab.astype(np.float32)
        lab[..., 0] = lab[..., 0] * 100.0 / 255.0
        lab[..., 1:] -= 128.0
        return lab
    except Exception:
        gray = _rgb_to_gray(image)[..., None] * 100.0
        ab = (image[..., 1:] - 0.5) * 255.0
        return np.concatenate([gray, ab], axis=-1)


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred - target) ** 2))
    if mse <= 1e-12:
        return 99.0
    return 20.0 * math.log10(1.0 / math.sqrt(mse))


def ssim_simple(pred: np.ndarray, target: np.ndarray) -> float:
    x = _rgb_to_gray(pred)
    y = _rgb_to_gray(target)
    c1 = 0.01**2
    c2 = 0.03**2
    mux = x.mean()
    muy = y.mean()
    sigx = x.var()
    sigy = y.var()
    sigxy = ((x - mux) * (y - muy)).mean()
    value = ((2 * mux * muy + c1) * (2 * sigxy + c2)) / ((mux**2 + muy**2 + c1) * (sigx + sigy + c2))
    return float(np.clip(value, -1.0, 1.0))


def uciqe(image: np.ndarray) -> float:
    lab = _rgb_to_lab(image)
    chroma = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
    sigma_c = float(np.std(chroma))
    con_l = float(np.percentile(lab[..., 0], 99) - np.percentile(lab[..., 0], 1))
    mu_s = float(np.mean(chroma / np.sqrt(chroma**2 + lab[..., 0] ** 2 + 1e-6)))
    return 0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s


def _eme(channel: np.ndarray, block_size: int = 8) -> float:
    h, w = channel.shape
    values = []
    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            block = channel[y : y + block_size, x : x + block_size]
            if block.size == 0:
                continue
            max_v = float(block.max()) + 1e-6
            min_v = float(block.min()) + 1e-6
            values.append(math.log(max_v / min_v))
    return float(np.mean(values)) if values else 0.0


def uiqm(image: np.ndarray) -> float:
    r, g, b = image[..., 0], image[..., 1], image[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    colorfulness = math.sqrt(float(np.var(rg) + np.var(yb))) + 0.3 * math.sqrt(float(np.mean(rg) ** 2 + np.mean(yb) ** 2))
    gray = _rgb_to_gray(image)
    gy, gx = np.gradient(gray)
    sharpness = float(np.mean(np.sqrt(gx**2 + gy**2)))
    contrast = _eme(gray + 1e-4)
    return 0.0282 * colorfulness + 0.2953 * sharpness + 3.5753 * contrast


def compute_quality_metrics(original: np.ndarray, enhanced: np.ndarray, target: np.ndarray | None = None) -> Dict[str, float]:
    metrics = {
        "uciqe": round(float(uciqe(enhanced)), 4),
        "uiqm": round(float(uiqm(enhanced)), 4),
        "mean_luma_before": round(float(_rgb_to_gray(original).mean()), 4),
        "mean_luma_after": round(float(_rgb_to_gray(enhanced).mean()), 4),
    }
    if target is not None:
        metrics["psnr"] = round(float(psnr(enhanced, target)), 4)
        metrics["ssim"] = round(float(ssim_simple(enhanced, target)), 4)
    else:
        metrics["delta_uciqe"] = round(float(uciqe(enhanced) - uciqe(original)), 4)
        metrics["delta_uiqm"] = round(float(uiqm(enhanced) - uiqm(original)), 4)
    return metrics
