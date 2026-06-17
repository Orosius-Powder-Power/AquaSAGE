from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml
from PIL import Image

from aquasage.inference.classical import classical_underwater_enhance
from aquasage.metrics.quality import compute_quality_metrics
from aquasage.models import AquaSAGEConfig, AquaSAGENet
from aquasage.utils.image_io import numpy_to_pil, pil_to_numpy, resize_max_side


@dataclass
class EnhancementResult:
    image: Image.Image
    saliency: Image.Image | None
    metrics: Dict[str, float]
    mode_used: str
    elapsed_ms: float


class EnhancementPipeline:
    def __init__(self, config_path: str | Path = "configs/inference.yaml"):
        self.config_path = Path(config_path)
        self.config = self._load_config(self.config_path)
        self.device = self._resolve_device(self.config.get("device", "auto"))
        self.weights_path = Path(self.config.get("weights", "weights/aquasage_best.pt"))
        self.model: AquaSAGENet | None = None
        self.weight_loaded = False
        self.load_model()

    @staticmethod
    def _load_config(path: Path) -> Dict[str, Any]:
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                return yaml.safe_load(handle) or {}
        return {}

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def load_model(self) -> None:
        model_cfg_path = Path("configs/model.yaml")
        model_cfg = {}
        if model_cfg_path.exists():
            with model_cfg_path.open("r", encoding="utf-8") as handle:
                model_cfg = (yaml.safe_load(handle) or {}).get("model", {})
        cfg = AquaSAGEConfig(
            channels=int(model_cfg.get("channels", 48)),
            stages=int(model_cfg.get("stages", 4)),
            pyramid_levels=int(model_cfg.get("pyramid_levels", 3)),
            attention_heads=int(model_cfg.get("attention_heads", 4)),
            window_size=int(model_cfg.get("window_size", 8)),
            ssm_backend=str(model_cfg.get("ssm_backend", "mamba")),
            require_mamba=bool(model_cfg.get("require_mamba", False)),
        )
        self.model = AquaSAGENet(cfg).to(self.device).eval()
        if self.weights_path.exists():
            state = torch.load(self.weights_path, map_location=self.device)
            if isinstance(state, dict) and "model" in state:
                state = state["model"]
            self.model.load_state_dict(state, strict=False)
            self.weight_loaded = True

    def status(self) -> Dict[str, Any]:
        return {
            "device": str(self.device),
            "weight_loaded": self.weight_loaded,
            "weights": str(self.weights_path),
            "default_mode": self.config.get("mode", "auto"),
        }

    def enhance(
        self,
        image: Image.Image,
        mode: str = "auto",
        strength: float = 1.0,
        return_saliency: bool = False,
        return_metrics: bool = True,
    ) -> EnhancementResult:
        start = time.perf_counter()
        mode = mode if mode in {"auto", "model", "classical"} else "auto"
        if mode == "classical" or (mode == "auto" and not self.weight_loaded):
            enhanced = classical_underwater_enhance(image, strength=strength)
            saliency = self._classical_saliency(image, enhanced) if return_saliency else None
            mode_used = "classical"
        else:
            enhanced, saliency = self._model_enhance(image, strength=strength, return_saliency=return_saliency)
            mode_used = "model"
        elapsed = (time.perf_counter() - start) * 1000.0
        metrics = compute_quality_metrics(pil_to_numpy(image), pil_to_numpy(enhanced)) if return_metrics else {}
        metrics["elapsed_ms"] = round(elapsed, 2)
        return EnhancementResult(enhanced, saliency, metrics, mode_used, elapsed)

    def _model_enhance(self, image: Image.Image, strength: float, return_saliency: bool) -> tuple[Image.Image, Image.Image | None]:
        if self.model is None:
            raise RuntimeError("AquaSAGE model is not initialized.")
        max_side = int(self.config.get("max_side", 1600))
        resized, _ = resize_max_side(image, max_side)
        tensor = torch.from_numpy(pil_to_numpy(resized).transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            if return_saliency:
                output, saliency_tensor = self.model(tensor, return_saliency=True)
            else:
                output = self.model(tensor, return_saliency=False)
                saliency_tensor = None
            if strength != 1.0:
                output = torch.clamp(tensor + (output - tensor) * float(strength), 0.0, 1.0)
        arr = output.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
        enhanced = numpy_to_pil(arr).resize(image.size, Image.Resampling.LANCZOS)
        saliency_img = None
        if saliency_tensor is not None:
            sal = saliency_tensor.squeeze().detach().cpu().numpy()
            sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-6)
            saliency_img = Image.fromarray((sal * 255).astype(np.uint8), mode="L").resize(image.size, Image.Resampling.BILINEAR)
        return enhanced, saliency_img

    @staticmethod
    def _classical_saliency(original: Image.Image, enhanced: Image.Image) -> Image.Image:
        before = pil_to_numpy(original)
        after = pil_to_numpy(enhanced)
        diff = np.abs(after - before).mean(axis=2)
        diff = (diff - diff.min()) / (diff.max() - diff.min() + 1e-6)
        return Image.fromarray((diff * 255).astype(np.uint8), mode="L")
