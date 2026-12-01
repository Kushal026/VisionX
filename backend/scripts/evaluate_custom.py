"""
Custom YOLO Model Evaluation Script for VisionX.

Evaluates a trained custom model on unseen validation images in dataset/images/val
and reports real Precision, Recall, F1-score, mAP@0.5, mAP@0.5:0.95, and latency.
"""

import argparse
import json
from pathlib import Path
import sys
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
DATASET_DIR = ROOT_DIR / "dataset"
DEFAULT_DATA_YAML = DATASET_DIR / "custom.yaml"
DEFAULT_WEIGHTS = BACKEND_DIR / "custom_visionx.pt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate custom VisionX YOLO model")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    args = parser.parse_args()

    if not args.weights.exists():
        print(
            f"ERROR: Trained weights not found at {args.weights}. "
            "Run backend/scripts/train_custom.py with real labeled images first.",
            file=sys.stderr,
        )
        sys.exit(1)

    val_images_dir = DATASET_DIR / "images" / "val"
    val_images = [
        p
        for p in val_images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not val_images:
        print(
            f"ERROR: No unseen validation images found in {val_images_dir}.",
            file=sys.stderr,
        )
        sys.exit(1)

    model = YOLO(str(args.weights))
    metrics = model.val(
        data=str(args.data.resolve()),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        verbose=False,
        plots=False,
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    f1 = (
        round((2 * precision * recall) / (precision + recall), 4)
        if (precision + recall) > 0
        else 0.0
    )
    infer_ms = float(metrics.speed.get("inference", 0.0))

    summary = {
        "weights": str(args.weights),
        "val_images": len(val_images),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": f1,
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
        "inference_ms": round(infer_ms, 2),
        "fps": round(1000.0 / infer_ms, 2) if infer_ms > 0 else 0.0,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
