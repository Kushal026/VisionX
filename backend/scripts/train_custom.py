"""
Custom YOLO Training Pipeline for VisionX.

Validates real YOLO-format images and labels in dataset/, trains a custom
detector with separate classes for visually similar objects, and saves the
resulting weights to backend/custom_visionx.pt.
"""

import argparse
from pathlib import Path
import shutil
import sys
import torch
from ultralytics import YOLO
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
DATASET_DIR = ROOT_DIR / "dataset"
DEFAULT_DATA_YAML = DATASET_DIR / "custom.yaml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def validate_yolo_split(
    images_dir: Path, labels_dir: Path, num_classes: int, split_name: str
) -> int:
    """Ensure real images and valid YOLO-format .txt annotations exist."""
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(
            f"Missing {split_name} directories: {images_dir} / {labels_dir}"
        )

    images = [
        p
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not images:
        raise ValueError(
            f"No real images found in {images_dir}. "
            f"Add labeled .{', .'.join(sorted(IMAGE_EXTENSIONS))} images before training."
        )

    matched = 0
    for img_path in images:
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            raise FileNotFoundError(
                f"Missing YOLO annotation file for {img_path.name}: expected {label_path}"
            )

        lines = [
            ln.strip()
            for ln in label_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        for line_no, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(
                    f"Invalid YOLO label in {label_path.name}:{line_no} "
                    f"(expected 'class_id x_center y_center width height')"
                )
            cls_id = int(parts[0])
            coords = [float(v) for v in parts[1:]]
            if not (0 <= cls_id < num_classes):
                raise ValueError(
                    f"Class ID {cls_id} out of range [0, {num_classes - 1}] in {label_path.name}:{line_no}"
                )
            if any(not (0.0 <= v <= 1.0) for v in coords):
                raise ValueError(
                    f"Normalized coordinates must be in [0, 1] in {label_path.name}:{line_no}"
                )
        matched += 1

    return matched


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom VisionX YOLO model")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--base-model", type=str, default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    if not args.data.exists():
        print(f"ERROR: Dataset config not found: {args.data}", file=sys.stderr)
        sys.exit(1)

    with args.data.open("r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    names = data_cfg.get("names", {})
    num_classes = len(names)
    if num_classes == 0:
        print("ERROR: No classes defined in custom.yaml.", file=sys.stderr)
        sys.exit(1)

    try:
        train_count = validate_yolo_split(
            DATASET_DIR / "images" / "train",
            DATASET_DIR / "labels" / "train",
            num_classes,
            "train",
        )
        val_count = validate_yolo_split(
            DATASET_DIR / "images" / "val",
            DATASET_DIR / "labels" / "val",
            num_classes,
            "val",
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"DATASET VALIDATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)

    print(
        f"Validated {train_count} train and {val_count} val labeled images "
        f"across {num_classes} classes."
    )

    base_path = Path(args.base_model)
    if not base_path.is_absolute():
        base_path = BACKEND_DIR / args.base_model

    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(base_path))
    results = model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(BACKEND_DIR / "runs"),
        name="custom_visionx",
        exist_ok=True,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if best_weights.exists():
        dest = BACKEND_DIR / "custom_visionx.pt"
        shutil.copy2(best_weights, dest)
        print(f"Saved custom trained model to: {dest}")
    else:
        print("Training completed, but best.pt was not found.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
