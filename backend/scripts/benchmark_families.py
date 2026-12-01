"""
Comprehensive Model Family Benchmark for VisionX.

Compares:
1. YOLO11s & YOLO11m (conventional baselines)
2. YOLO26s (newer conventional detector)
3. YOLO-World (yolov8s-worldv2.pt, open-vocabulary)
4. YOLOE (yoloe-11s-seg.pt, open-vocabulary)

Measures Precision, Recall, F1-score, mAP@0.5, mAP@0.5:0.95,
inference latency (ms), actual throughput (FPS), and RSS memory delta (MB).
"""

import gc
import json
from pathlib import Path
import sys
import time
import psutil
import torch
from ultralytics import YOLO, YOLOWorld, YOLOE

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

COCO8_CLASSES_SUBSET = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter",
    "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
    "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase",
    "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


def get_rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def run_benchmark(family: str, model_name: str, imgsz: int = 640) -> dict:
    gc.collect()
    mem_before = get_rss_mb()
    model_path = str(BACKEND_DIR / model_name)

    try:
        t_load_start = time.perf_counter()
        if family == "yoloworld":
            model = YOLOWorld(model_path)
            model.set_classes(COCO8_CLASSES_SUBSET)
        elif family == "yoloe":
            model = YOLOE(model_path)
            model.set_classes(COCO8_CLASSES_SUBSET, model.get_text_pe(COCO8_CLASSES_SUBSET))
        else:
            model = YOLO(model_path)
        load_ms = round((time.perf_counter() - t_load_start) * 1000, 1)
        mem_after = get_rss_mb()

        metrics = model.val(
            data="coco8.yaml",
            imgsz=imgsz,
            conf=0.25,
            iou=0.45,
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
        fps = round(1000.0 / infer_ms, 2) if infer_ms > 0 else 0.0

        res = {
            "family": family,
            "model": model_name,
            "status": "ok",
            "imgsz": imgsz,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": f1,
            "map50": round(float(metrics.box.map50), 4),
            "map50_95": round(float(metrics.box.map), 4),
            "inference_ms": round(infer_ms, 2),
            "fps": fps,
            "load_ms": load_ms,
            "memory_delta_mb": round(max(0.0, mem_after - mem_before), 1),
        }
    except Exception as exc:
        res = {
            "family": family,
            "model": model_name,
            "status": "error",
            "error": str(exc),
        }

    del model
    gc.collect()
    return res


if __name__ == "__main__":
    specs = [
        ("yolo", "yolo11s.pt"),
        ("yolo", "yolo11m.pt"),
        ("yolo", "yolo26s.pt"),
        ("yoloworld", "yolov8s-worldv2.pt"),
        ("yoloe", "yoloe-11s-seg.pt"),
    ]
    results = {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "benchmarks": [run_benchmark(fam, name) for fam, name in specs],
    }
    print(json.dumps(results, indent=2))
