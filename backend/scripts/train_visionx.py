"""
Hardware-Adaptive VisionX 500+ Category Training Pipeline.

Trains an Ultralytics YOLO detector on dataset/visionx_500plus.yaml using
transfer learning, checkpointing, resumable training, early stopping,
and saves the best weights to backend/weights/visionx_custom_best.pt.
"""

import argparse
from pathlib import Path
import shutil
import sys
import torch
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
WEIGHTS_DIR = BACKEND_DIR / "weights"
DEFAULT_DATA_YAML = ROOT_DIR / "dataset" / "visionx_500plus.yaml"
DEFAULT_RUN_DIR = BACKEND_DIR / "runs" / "visionx_500plus"


def select_safe_batch_size(requested_batch: int | None) -> int:
    if requested_batch is not None and requested_batch > 0:
        return requested_batch
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return 16 if vram_gb >= 8.0 else 8
    return 4


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VisionX 500+ category YOLO model")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--base-model", type=str, default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--save-period", type=int, default=5)
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt checkpoint")
    args = parser.parse_args()

    if not args.data.exists():
        print(
            f"ERROR: Dataset YAML not found at {args.data}. "
            "Run dataset/scripts/prepare_dataset.py first.",
            file=sys.stderr,
        )
        sys.exit(1)

    train_imgs = list((ROOT_DIR / "dataset" / "processed" / "images" / "train").glob("*"))
    train_imgs = [p for p in train_imgs if p.is_file() and p.name != ".gitkeep"]
    if not train_imgs:
        print(
            "ERROR: No training images found in dataset/processed/images/train. "
            "Run dataset/scripts/prepare_dataset.py first.",
            file=sys.stderr,
        )
        sys.exit(1)

    device = "0" if torch.cuda.is_available() else "cpu"
    batch_size = select_safe_batch_size(args.batch)

    if args.resume:
        last_ckpt = DEFAULT_RUN_DIR / "weights" / "last.pt"
        if not last_ckpt.exists():
            print(f"ERROR: Cannot resume; checkpoint not found at {last_ckpt}", file=sys.stderr)
            sys.exit(1)
        model = YOLO(str(last_ckpt))
        print(f"Resuming training from {last_ckpt} on device={device}, batch={batch_size}")
        results = model.train(resume=True)
    else:
        base_path = Path(args.base_model)
        if not base_path.is_absolute():
            base_path = BACKEND_DIR / args.base_model
        model = YOLO(str(base_path))
        print(
            f"Starting transfer learning from {base_path.name} on device={device}, "
            f"imgsz={args.imgsz}, batch={batch_size}, epochs={args.epochs}"
        )
        results = model.train(
            data=str(args.data.resolve()),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=batch_size,
            patience=args.patience,
            save_period=args.save_period,
            device=device,
            project=str(BACKEND_DIR / "runs"),
            name="visionx_500plus",
            exist_ok=True,
        )

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    last_pt = Path(results.save_dir) / "weights" / "last.pt"
    source_ckpt = best_pt if best_pt.exists() else last_pt

    if source_ckpt.exists():
        dest = WEIGHTS_DIR / "visionx_custom_best.pt"
        shutil.copy2(source_ckpt, dest)
        print(f"Saved best checkpoint to: {dest}")
    else:
        print("Training finished, but no checkpoint was produced.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
