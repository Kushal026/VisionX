"""
Export backend/weights/visionx_custom_best.pt for portable deployment
(ONNX or TorchScript).
"""

import argparse
from pathlib import Path
import sys
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_WEIGHTS = ROOT_DIR / "backend" / "weights" / "visionx_custom_best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export VisionX trained model")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--format", default="onnx", choices=["onnx", "torchscript"])
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    if not args.weights.exists():
        print(f"ERROR: Weights not found at {args.weights}", file=sys.stderr)
        sys.exit(1)

    model = YOLO(str(args.weights))
    exported_path = model.export(format=args.format, imgsz=args.imgsz)
    print(f"Exported model to: {exported_path}")


if __name__ == "__main__":
    main()
