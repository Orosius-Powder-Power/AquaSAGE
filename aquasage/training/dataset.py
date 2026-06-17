from __future__ import annotations

import random
from pathlib import Path
from typing import Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import RandomCrop
from torchvision.transforms import functional as TF


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(path: Path) -> list[Path]:
    return sorted([p for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXTS])


class PairedUnderwaterDataset(Dataset):
    def __init__(self, input_dir: str | Path, target_dir: str | Path, image_size: int = 256, augment: bool = True):
        self.input_dir = Path(input_dir)
        self.target_dir = Path(target_dir)
        self.image_size = image_size
        self.augment = augment
        self.inputs = list_images(self.input_dir)
        if not self.inputs:
            raise FileNotFoundError(f"No images found in {self.input_dir}")

    def __len__(self) -> int:
        return len(self.inputs)

    def _target_for(self, input_path: Path) -> Path:
        candidate = self.target_dir / input_path.name
        if candidate.exists():
            return candidate
        matches = list(self.target_dir.glob(f"{input_path.stem}.*"))
        if matches:
            return matches[0]
        raise FileNotFoundError(f"Target image for {input_path.name} not found in {self.target_dir}")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        input_path = self.inputs[idx]
        target_path = self._target_for(input_path)
        inp = Image.open(input_path).convert("RGB")
        tgt = Image.open(target_path).convert("RGB")
        inp, tgt = self._transform_pair(inp, tgt)
        return inp, tgt

    def _transform_pair(self, inp: Image.Image, tgt: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.image_size:
            if self.augment:
                scale = random.uniform(1.0, 1.4)
                resize_to = int(self.image_size * scale)
                inp = TF.resize(inp, resize_to, interpolation=TF.InterpolationMode.BICUBIC)
                tgt = TF.resize(tgt, resize_to, interpolation=TF.InterpolationMode.BICUBIC)
                i, j, h, w = RandomCrop.get_params(inp, (self.image_size, self.image_size))
                inp = TF.crop(inp, i, j, h, w)
                tgt = TF.crop(tgt, i, j, h, w)
                if random.random() < 0.5:
                    inp = TF.hflip(inp)
                    tgt = TF.hflip(tgt)
            else:
                inp = TF.resize(inp, [self.image_size, self.image_size], interpolation=TF.InterpolationMode.BICUBIC)
                tgt = TF.resize(tgt, [self.image_size, self.image_size], interpolation=TF.InterpolationMode.BICUBIC)
        return TF.to_tensor(inp), TF.to_tensor(tgt)


class UnpairedUnderwaterDataset(Dataset):
    def __init__(self, poor_dir: str | Path, good_dir: str | Path, image_size: int = 256):
        self.poor = list_images(Path(poor_dir))
        self.good = list_images(Path(good_dir))
        self.image_size = image_size
        if not self.poor or not self.good:
            raise FileNotFoundError("Unpaired dataset requires non-empty poor and good directories.")

    def __len__(self) -> int:
        return max(len(self.poor), len(self.good))

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        poor = Image.open(self.poor[idx % len(self.poor)]).convert("RGB")
        good = Image.open(random.choice(self.good)).convert("RGB")
        poor = TF.resize(poor, [self.image_size, self.image_size], interpolation=TF.InterpolationMode.BICUBIC)
        good = TF.resize(good, [self.image_size, self.image_size], interpolation=TF.InterpolationMode.BICUBIC)
        return TF.to_tensor(poor), TF.to_tensor(good)
