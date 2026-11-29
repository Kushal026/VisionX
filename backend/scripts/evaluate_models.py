"""
Model & Configuration Evaluation Script for VisionX.

Benchmarks Ultralytics YOLOv8n, YOLO11n, YOLO11s, and YOLO11m on the labeled
COCO8 ground-truth dataset to measure real Precision, Recall, F1-score,
mAP@0.5, mAP@0.5:0.95, and CPU inference latency/FPS.
"""

import json
from pathlib import Path
import sys
import torch
from ultralytics import YOLO

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))


def evaluate_model(model_name: str, imgsz: int, conf: float = 0.25, iou: float = 0.45) -> dict:
    model_path = BACKEND_DIR / model_name
    model = YOLO(str(model_path))
    metrics = model.val(
        data="coco8.yaml",
        imgsz=imgsz,
        conf=conf,
        iou=iou,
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
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    infer_ms = float(metrics.speed.get("inference", 0.0))
    fps = round(1000.0 / infer_ms, 2) if infer_ms > 0 else 0.0

    return {
        "model": model_name,
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": f1,
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "inference_ms": round(infer_ms, 2),
        "fps": fps,
    }


if __name__ == "__main__":
    results = {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "dataset": "coco8.yaml",
        "benchmarks": [
            evaluate_model("yolo11n.pt", imgsz=640),
            evaluate_model("yolo11s.pt", imgsz=640),
            evaluate_model("yolo11m.pt", imgsz=640),
            evaluate_model("yolo11s.pt", imgsz=960),
        ],
    }
    print(json.dumps(results, indent=2))
