from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from aquasage.training.dataset import IMAGE_EXTS, list_images


def _link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "hardlink":
        try:
            dst.hardlink_to(src)
        except OSError:
            shutil.copy2(src, dst)
    else:
        dst.symlink_to(src.resolve())


def _target_for(source: Path, target_dir: Path) -> Path | None:
    exact = target_dir / source.name
    if exact.exists():
        return exact
    matches = sorted([p for p in target_dir.rglob(f"{source.stem}.*") if p.suffix.lower() in IMAGE_EXTS])
    return matches[0] if matches else None


def prepare_paired(
    input_dir: Path,
    target_dir: Path,
    output_dir: Path,
    val_ratio: float,
    seed: int,
    mode: str,
    prefix: str,
) -> dict:
    sources = list_images(input_dir)
    pairs = []
    missing = []
    for src in sources:
        tgt = _target_for(src, target_dir)
        if tgt is None:
            missing.append(str(src))
        else:
            pairs.append((src, tgt))
    rng = random.Random(seed)
    rng.shuffle(pairs)
    val_count = max(1, int(len(pairs) * val_ratio)) if pairs else 0
    val_pairs = pairs[:val_count]
    train_pairs = pairs[val_count:]
    for split, split_pairs in (("train", train_pairs), ("val", val_pairs)):
        for idx, (src, tgt) in enumerate(split_pairs, 1):
            suffix = src.suffix.lower()
            name = f"{prefix}_{idx:06d}{suffix}"
            _link_or_copy(src, output_dir / split / "input" / name, mode)
            _link_or_copy(tgt, output_dir / split / "target" / name, mode)
    manifest = {
        "input_dir": str(input_dir),
        "target_dir": str(target_dir),
        "output_dir": str(output_dir),
        "total_pairs": len(pairs),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "missing_targets": missing[:50],
        "missing_count": len(missing),
        "mode": mode,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{prefix}_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare paired UIE datasets into AquaSAGE canonical layout.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--target-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["symlink", "hardlink", "copy"], default="symlink")
    parser.add_argument("--prefix", default="uie")
    args = parser.parse_args()
    manifest = prepare_paired(
        Path(args.input_dir),
        Path(args.target_dir),
        Path(args.output_dir),
        args.val_ratio,
        args.seed,
        args.mode,
        args.prefix,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
