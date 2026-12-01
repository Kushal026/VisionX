"""
Evaluate the trained VisionX model on the held-out test split and compare
against a baseline checkpoint on the same test images.
"""

import argparse
import json
from pathlib import Path
import sys
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
DEFAULT_WEIGHTS = BACKEND_DIR / "weights" / "visionx_custom_best.pt"
DEFAULT_DATA_YAML = ROOT_DIR / "dataset" / "visionx_500plus.yaml"


def _eval_weights(weights_path: Path, data_yaml: Path, split: str, imgsz: int) -> dict:
    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(data_yaml.resolve()),
        split=split,
        imgsz=imgsz,
        conf=0.25,
        iou=0.50,
        verbose=False,
        plots=False,
    )
    p = float(metrics.box.mp)
    r = float(metrics.box.mr)
    f1 = round((2 * p * r) / (p + r), 4) if (p + r) > 0 else 0.0
    infer_ms = float(metrics.speed.get("inference", 0.0))
    return {
        "weights": weights_path.name,
        "split": split,
        "imgsz": imgsz,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1_score": f1,
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
        "inference_ms": round(infer_ms, 2),
        "fps": round(1000.0 / infer_ms, 2) if infer_ms > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VisionX custom trained model")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--baseline", type=Path, default=BACKEND_DIR / "yolov8n.pt")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    if not args.weights.exists():
        print(f"ERROR: Trained weights not found at {args.weights}", file=sys.stderr)
        sys.exit(1)

    split_dir = ROOT_DIR / "dataset" / "processed" / "images" / args.split
    imgs = [p for p in split_dir.glob("*") if p.is_file() and p.name != ".gitkeep"]
    if not imgs:
        print(f"ERROR: No images found in {split_dir}", file=sys.stderr)
        sys.exit(1)

    report = {
        "custom_model": _eval_weights(args.weights, args.data, args.split, args.imgsz),
    }
    if args.baseline.exists():
        report["baseline_model"] = _eval_weights(
            args.baseline, args.data, args.split, args.imgsz
        )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
