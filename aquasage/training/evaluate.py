from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision.transforms import functional as TF
from tqdm import tqdm

from aquasage.metrics.quality import compute_quality_metrics
from aquasage.models import AquaSAGEConfig, AquaSAGENet
from aquasage.training.dataset import PairedUnderwaterDataset
from aquasage.utils.image_io import numpy_to_pil


def _load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _build_model(config: dict, checkpoint_path: Path, device: torch.device) -> AquaSAGENet:
    model_cfg = config.get("model", {})
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "config" in state:
        model_cfg = state["config"].get("model", model_cfg)
    allowed = set(AquaSAGEConfig.__dataclass_fields__.keys())
    model = AquaSAGENet(AquaSAGEConfig(**{k: v for k, v in model_cfg.items() if k in allowed})).to(device)
    weights = state["model"] if isinstance(state, dict) and "model" in state else state
    model.load_state_dict(weights, strict=False)
    model.eval()
    return model


def evaluate(config_path: str, checkpoint: str, output_dir: str, save_images: bool, max_items: int | None) -> None:
    cfg = _load_config(config_path)
    if os.environ.get("AQUASAGE_DATA_ROOT"):
        cfg.setdefault("data", {})["root"] = os.environ["AQUASAGE_DATA_ROOT"]
    data = cfg["data"]
    root = Path(data["root"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = PairedUnderwaterDataset(root / data["val_input"], root / data["val_target"], image_size=0, augment=False)
    model = _build_model(cfg, Path(checkpoint), device)
    out_dir = Path(output_dir)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    metrics = []
    with torch.inference_mode():
        limit = len(dataset) if max_items is None else min(max_items, len(dataset))
        for idx in tqdm(range(limit), desc="evaluate"):
            x, y = dataset[idx]
            pred = model(x.unsqueeze(0).to(device)).squeeze(0).cpu().clamp(0, 1)
            pred_np = pred.permute(1, 2, 0).numpy()
            x_np = x.permute(1, 2, 0).numpy()
            y_np = y.permute(1, 2, 0).numpy()
            item = compute_quality_metrics(x_np, pred_np, y_np)
            item["index"] = idx
            metrics.append(item)
            if save_images:
                numpy_to_pil(pred_np).save(image_dir / f"{idx:05d}_enhanced.png")
                numpy_to_pil(x_np).save(image_dir / f"{idx:05d}_input.png")
                numpy_to_pil(y_np).save(image_dir / f"{idx:05d}_target.png")
    summary = {}
    for key in metrics[0].keys() if metrics else []:
        if key == "index":
            continue
        values = [float(m[key]) for m in metrics if key in m]
        summary[key] = round(float(np.mean(values)), 6)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AquaSAGE on paired validation/test data.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="runs/eval")
    parser.add_argument("--save-images", action="store_true")
    parser.add_argument("--max-items", type=int, default=None)
    args = parser.parse_args()
    evaluate(args.config, args.checkpoint, args.output_dir, args.save_images, args.max_items)


if __name__ == "__main__":
    main()
