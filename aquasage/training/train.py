from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from aquasage.models import AquaSAGEConfig, AquaSAGENet
from aquasage.training.dataset import PairedUnderwaterDataset, UnpairedUnderwaterDataset
from aquasage.training.losses import AquaSAGELoss


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def build_loaders(cfg: dict) -> tuple[DataLoader, DataLoader | None]:
    data = cfg["data"]
    root = Path(data["root"])
    image_size = int(data.get("image_size", 256))
    if data.get("paired", True):
        train_ds = PairedUnderwaterDataset(root / data["train_input"], root / data["train_target"], image_size, augment=True)
        val_ds = None
        if data.get("val_input") and (root / data["val_input"]).exists():
            val_ds = PairedUnderwaterDataset(root / data["val_input"], root / data["val_target"], image_size, augment=False)
    else:
        train_ds = UnpairedUnderwaterDataset(root / "train/poor", root / "train/good", image_size)
        val_ds = None
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["training"].get("batch_size", 8)),
        shuffle=True,
        num_workers=int(data.get("num_workers", 4)),
        pin_memory=True,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=int(data.get("num_workers", 4))) if val_ds else None
    )
    return train_loader, val_loader


def validate(model: AquaSAGENet, loader: DataLoader, criterion: AquaSAGELoss, device: torch.device) -> float:
    model.eval()
    losses = []
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            pred = model(x)
            loss, _ = criterion(pred, y)
            losses.append(float(loss.cpu()))
    model.train()
    return float(np.mean(losses)) if losses else 0.0


def train(config_path: str) -> None:
    cfg = load_config(config_path)
    if os.environ.get("AQUASAGE_DATA_ROOT"):
        cfg.setdefault("data", {})["root"] = os.environ["AQUASAGE_DATA_ROOT"]
    if os.environ.get("AQUASAGE_RUN_DIR"):
        cfg.setdefault("training", {})["save_dir"] = os.environ["AQUASAGE_RUN_DIR"]
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg.get("device", "auto"))
    model_cfg = cfg.get("model", {})
    allowed = set(AquaSAGEConfig.__dataclass_fields__.keys())
    model = AquaSAGENet(AquaSAGEConfig(**{k: v for k, v in model_cfg.items() if k in allowed})).to(device)
    train_loader, val_loader = build_loaders(cfg)
    criterion = AquaSAGELoss(cfg.get("loss", {}))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"].get("lr", 2e-4)),
        weight_decay=float(cfg["training"].get("weight_decay", 1e-6)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg["training"].get("amp", True)) and device.type == "cuda")
    save_dir = Path(cfg["training"].get("save_dir", "runs"))
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "config.snapshot.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    best = float("inf")
    grad_accum = int(cfg["training"].get("grad_accum_steps", 1))
    epochs = int(cfg["training"].get("epochs", 120))
    for epoch in range(1, epochs + 1):
        model.train()
        progress = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}")
        optimizer.zero_grad(set_to_none=True)
        running = []
        for step, (x, y) in enumerate(progress, 1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                pred = model(x)
                loss, parts = criterion(pred, y)
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            if step % grad_accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            running.append(float(loss.detach().cpu()) * grad_accum)
            progress.set_postfix(loss=f"{np.mean(running[-20:]):.4f}", **{k: f"{v:.3f}" for k, v in parts.items()})
        val_loss = validate(model, val_loader, criterion, device) if val_loader else float(np.mean(running))
        checkpoint = {"model": model.state_dict(), "epoch": epoch, "val_loss": val_loss, "config": cfg}
        torch.save(checkpoint, save_dir / "last.pt")
        if val_loss < best:
            best = val_loss
            torch.save(checkpoint, save_dir / "best.pt")
        print(f"epoch={epoch} train_loss={np.mean(running):.6f} val_loss={val_loss:.6f} best={best:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AquaSAGE underwater image enhancer.")
    parser.add_argument("--config", default="configs/train.yaml")
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
