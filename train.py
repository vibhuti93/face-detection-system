"""Reproducible YOLO face-detector training script (local GPU or Colab T4).

Fixes original notebook bugs:
  - Deterministic train/val split with --seed (default: 42).
  - Handles datasets with or without a pre-existing data.yaml.
  - Disables interactive W&B prompts by default (WANDB_MODE=disabled).
  - Selects GPU ('0') or CPU ('cpu') explicitly via ultralytics_device().
  - Avoids legacy THU-MIG/yolov10 fork incompatibilities.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import shutil
import zipfile
from pathlib import Path

import yaml

from face_sentinel.config import ultralytics_device

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _find_dataset_dirs(root: Path) -> tuple[Path, Path]:
    """Deterministically locate 'images' and 'labels' directories under root."""
    image_dirs: list[tuple[int, Path]] = []
    label_dirs: list[tuple[int, Path]] = []

    for current in sorted(p for p in root.rglob("*") if p.is_dir()):
        files = [f for f in current.iterdir() if f.is_file()]
        img_count = sum(1 for f in files if f.suffix.lower() in IMAGE_EXTENSIONS)
        txt_count = sum(1 for f in files if f.suffix.lower() == ".txt")
        if current.name.lower() == "images" and img_count > 0:
            image_dirs.append((img_count, current))
        elif current.name.lower() == "labels" and txt_count > 0:
            label_dirs.append((txt_count, current))

    if not image_dirs:
        for current in sorted(p for p in root.rglob("*") if p.is_dir()):
            img_count = sum(
                1 for f in current.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            )
            if img_count > 0:
                image_dirs.append((img_count, current))

    if not label_dirs:
        for current in sorted(p for p in root.rglob("*") if p.is_dir()):
            txt_count = sum(
                1 for f in current.iterdir() if f.is_file() and f.suffix.lower() == ".txt"
            )
            if txt_count > 0:
                label_dirs.append((txt_count, current))

    if not image_dirs or not label_dirs:
        raise FileNotFoundError(
            f"Could not locate both image and label folders inside '{root}'."
        )

    # Pick the directory with the most files deterministically (tie-break by path).
    best_images = sorted(image_dirs, key=lambda item: (-item[0], str(item[1])))[0][1]
    best_labels = sorted(label_dirs, key=lambda item: (-item[0], str(item[1])))[0][1]
    return best_images, best_labels


def _normalize_existing_yaml(yaml_path: Path, out_yaml: Path) -> Path:
    """Rewrite relative train/val/test paths in an existing YAML to absolute paths."""
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML dataset config: {yaml_path}")

    base_dir = yaml_path.parent.resolve()
    config = dict(raw)
    config["path"] = str(base_dir)
    for key in ("train", "val", "test"):
        val = config.get(key)
        if isinstance(val, str) and val and not Path(val).is_absolute():
            candidate = (base_dir / val).resolve()
            config[key] = str(candidate)

    if "names" not in config:
        config["names"] = {0: "face"}

    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    return out_yaml


def prepare_dataset_split(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[Path, dict[str, int]]:
    """Deterministically split an images+labels directory into YOLO train/valid layout.

    Returns:
        (yaml_path, stats) where stats contains counts for train, valid, and missing_labels.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    src_root = Path(source_dir).resolve()
    dst_root = Path(output_dir).resolve()
    if not src_root.exists():
        raise FileNotFoundError(f"Source dataset directory not found: {src_root}")

    src_images, src_labels = _find_dataset_dirs(src_root)
    image_files = sorted(
        f for f in src_images.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )
    if len(image_files) < 2:
        raise ValueError(
            f"Need at least 2 images to split train/valid, found {len(image_files)} in {src_images}."
        )

    rng = random.Random(seed)
    rng.shuffle(image_files)
    val_count = max(1, int(round(len(image_files) * val_ratio)))
    val_count = min(val_count, len(image_files) - 1)
    valid_files = image_files[:val_count]
    train_files = image_files[val_count:]

    if dst_root.exists():
        shutil.rmtree(dst_root)
    for split in ("train", "valid"):
        (dst_root / split / "images").mkdir(parents=True, exist_ok=True)
        (dst_root / split / "labels").mkdir(parents=True, exist_ok=True)

    missing_labels = 0
    for split, files in (("train", train_files), ("valid", valid_files)):
        for img_file in files:
            lbl_file = src_labels / f"{img_file.stem}.txt"
            shutil.copy2(img_file, dst_root / split / "images" / img_file.name)
            if lbl_file.exists():
                shutil.copy2(lbl_file, dst_root / split / "labels" / lbl_file.name)
            else:
                missing_labels += 1
                logger.warning("Missing label file for image: %s", img_file.name)

    yaml_path = dst_root / "data.yaml"
    yaml_data = {
        "path": str(dst_root),
        "train": "train/images",
        "val": "valid/images",
        "names": {0: "face"},
    }
    yaml_path.write_text(yaml.safe_dump(yaml_data, sort_keys=False), encoding="utf-8")

    stats = {
        "total": len(image_files),
        "train": len(train_files),
        "valid": len(valid_files),
        "missing_labels": missing_labels,
    }
    return yaml_path, stats


def prepare_from_zip(
    zip_path: str | Path,
    work_dir: str | Path,
    output_dir: str | Path,
    *,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Path:
    """Extract a dataset zip and return a ready-to-use YOLO data.yaml path."""
    zp = Path(zip_path).resolve()
    if not zp.exists():
        raise FileNotFoundError(f"Dataset zip not found: {zp}")

    extract_dir = Path(work_dir).resolve()
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zp, "r") as zf:
        zf.extractall(extract_dir)

    yaml_candidates = sorted(
        p for p in extract_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".yaml", ".yml"}
    )
    if yaml_candidates:
        out_yaml = Path(output_dir).resolve() / "data.yaml"
        return _normalize_existing_yaml(yaml_candidates[0], out_yaml)

    yaml_path, stats = prepare_dataset_split(
        extract_dir, output_dir, val_ratio=val_ratio, seed=seed
    )
    logger.info("Split dataset stats: %s", stats)
    return yaml_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train.py",
        description="Reproducible YOLO face-detector training (GPU or CPU, W&B disabled).",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-yaml", type=str, help="Existing YOLO data.yaml path.")
    src.add_argument("--dataset-zip", type=str, help="Dataset .zip file to extract and prepare.")
    src.add_argument("--dataset-dir", type=str, help="Directory with images/ and labels/ subfolders.")

    parser.add_argument(
        "--work-dir", default="datasets/extracted", help="Temp extraction dir for --dataset-zip."
    )
    parser.add_argument(
        "--prepared-dir", default="datasets/prepared", help="Output dir for split dataset & data.yaml."
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.1, help="Validation split fraction (default: 0.1)."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for deterministic splitting/training."
    )
    parser.add_argument(
        "--weights", default="yolov8n.pt", help="Base pretrained YOLO weights to fine-tune."
    )
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50).")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16).")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size (default: 640).")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps.")
    parser.add_argument(
        "--project", default="runs/face_detect", help="Ultralytics output project directory."
    )
    parser.add_argument("--name", default="yolo_face", help="Experiment run name.")
    parser.add_argument(
        "--save-best", default=None, help="Optional destination path to copy best.pt after training."
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only extract/split dataset and write data.yaml without starting training.",
    )
    parser.add_argument(
        "--enable-wandb",
        action="store_true",
        help="Opt into Weights & Biases logging (disabled by default to avoid hangs).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    if not args.enable_wandb:
        os.environ["WANDB_MODE"] = "disabled"

    if args.data_yaml:
        data_yaml = Path(args.data_yaml).resolve()
        if not data_yaml.exists():
            raise FileNotFoundError(f"data.yaml not found: {data_yaml}")
    elif args.dataset_zip:
        data_yaml = prepare_from_zip(
            args.dataset_zip,
            args.work_dir,
            args.prepared_dir,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
    else:
        data_yaml, stats = prepare_dataset_split(
            args.dataset_dir,
            args.prepared_dir,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        print(f"Prepared split: {stats}")

    print(f"Using data.yaml: {data_yaml}")
    if args.prepare_only:
        return 0

    from ultralytics import YOLO

    device = ultralytics_device(args.device)
    print(f"Starting YOLO training | weights={args.weights} epochs={args.epochs} device={device}")
    model = YOLO(args.weights)
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        project=args.project,
        name=args.name,
        seed=args.seed,
        plots=True,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    print(f"Training complete. Best weights: {best_pt}")
    if args.save_best and best_pt.exists():
        dest = Path(args.save_best)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, dest)
        print(f"Copied best.pt -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
