from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from aquasage.utils.image_io import numpy_to_pil, pil_to_numpy


def _gray_world(image: np.ndarray) -> np.ndarray:
    means = image.reshape(-1, 3).mean(axis=0)
    gray = means.mean()
    balanced = image * (gray / (means + 1e-6))
    return np.clip(balanced, 0.0, 1.0)


def _clahe_luma(image: np.ndarray) -> np.ndarray:
    try:
        import cv2

        rgb = (np.clip(image, 0, 1) * 255).astype(np.uint8)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[..., 0] = clahe.apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
    except Exception:
        pil = numpy_to_pil(image)
        return pil_to_numpy(ImageEnhance.Contrast(pil).enhance(1.25))


def classical_underwater_enhance(image: Image.Image, strength: float = 1.0) -> Image.Image:
    strength = float(np.clip(strength, 0.0, 2.0))
    arr = pil_to_numpy(image)
    balanced = _gray_world(arr)
    contrast = _clahe_luma(balanced)
    enhanced = arr * (1.0 - min(strength, 1.0)) + contrast * min(strength, 1.0)
    if strength > 1.0:
        enhanced = contrast * (2.0 - strength) + _clahe_luma(contrast) * (strength - 1.0)
    pil = numpy_to_pil(enhanced)
    pil = ImageEnhance.Color(pil).enhance(1.0 + 0.18 * strength)
    pil = ImageEnhance.Sharpness(pil).enhance(1.0 + 0.35 * strength)
    detail = pil.filter(ImageFilter.UnsharpMask(radius=1.2, percent=int(80 * strength), threshold=3))
    return detail.convert("RGB")
