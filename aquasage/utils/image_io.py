from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image


def load_rgb_image(path_or_file) -> Image.Image:
    return Image.open(path_or_file).convert("RGB")


def pil_to_numpy(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB")).astype(np.float32) / 255.0


def numpy_to_pil(array: np.ndarray) -> Image.Image:
    array = np.clip(array, 0.0, 1.0)
    return Image.fromarray((array * 255.0 + 0.5).astype(np.uint8), mode="RGB")


def image_to_base64(image: Image.Image, fmt: str = "PNG") -> str:
    buffer = BytesIO()
    image.save(buffer, format=fmt)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def save_image(image: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def make_comparison_image(original: Image.Image, enhanced: Image.Image) -> Image.Image:
    width = min(original.width, enhanced.width)
    height = min(original.height, enhanced.height)
    left = original.resize((width, height))
    right = enhanced.resize((width, height))
    canvas = Image.new("RGB", (width * 2, height), (8, 22, 31))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (width, 0))
    return canvas


def resize_max_side(image: Image.Image, max_side: int | None) -> Tuple[Image.Image, float]:
    if not max_side or max(image.size) <= max_side:
        return image, 1.0
    scale = max_side / float(max(image.size))
    new_size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS), scale
