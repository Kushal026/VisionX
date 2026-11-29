from collections import Counter
from pathlib import Path
from threading import Lock
import time
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from app.services.preprocessing import analyze_and_preprocess_frame

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent


class ObjectDetector:
    """Thread-safe wrapper around Ultralytics YOLO with model variant caching & GPU/CPU fallback."""

    def __init__(
        self,
        model_path: str = "yolo11s.pt",
        default_confidence: float = 0.25,
        default_iou: float = 0.45,
        default_imgsz: int = 640,
    ):
        self.model_path = model_path
        self.default_confidence = default_confidence
        self.default_iou = default_iou
        self.default_imgsz = default_imgsz
        self.device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.use_half: bool = torch.cuda.is_available()
        self._model: YOLO | None = None
        self._model_cache: dict[str, YOLO] = {}
        self._lock = Lock()

        # Session telemetry accumulators
        self._frames_processed: int = 0
        self._total_detected_objects: int = 0
        self._max_category_counts: Counter[str] = Counter()
        self._confidence_sum: float = 0.0
        self._confidence_count: int = 0
        self._processing_ms_sum: float = 0.0
        self._min_processing_ms: float | None = None
        self._max_processing_ms: float | None = None

    def reset_session_metrics(self) -> None:
        """Reset session telemetry accumulators."""
        with self._lock:
            self._frames_processed = 0
            self._total_detected_objects = 0
            self._max_category_counts.clear()
            self._confidence_sum = 0.0
            self._confidence_count = 0
            self._processing_ms_sum = 0.0
            self._min_processing_ms = None
            self._max_processing_ms = None

    def get_session_metrics(self) -> dict[str, Any]:
        """Return aggregated real detection and performance metrics for the current session."""
        with self._lock:
            frames = self._frames_processed
            avg_conf = (
                round(self._confidence_sum / self._confidence_count, 4)
                if self._confidence_count > 0
                else 0.0
            )
            avg_ms = (
                round(self._processing_ms_sum / frames, 2) if frames > 0 else 0.0
            )
            avg_fps = round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0
            cat_counts = dict(self._max_category_counts)
            return {
                "total_detected_objects": self._total_detected_objects,
                "unique_tracked_objects": sum(cat_counts.values()),
                "avg_confidence": avg_conf,
                "avg_fps": avg_fps,
                "avg_processing_ms": avg_ms,
                "min_processing_ms": round(self._min_processing_ms or 0.0, 2),
                "max_processing_ms": round(self._max_processing_ms or 0.0, 2),
                "frames_processed": frames,
                "category_counts": cat_counts,
            }

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def get_model(self) -> YOLO | None:
        """Return the currently active YOLO model instance."""
        return self._model

    def _warmup(self, model: YOLO) -> None:
        """Run a lightweight warmup pass so initial inference has minimal cold-start latency."""
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        with torch.inference_mode():
            model.predict(
                source=dummy,
                imgsz=320,
                conf=0.25,
                device=self.device,
                half=self.use_half,
                verbose=False,
            )

    def load_model(self, model_path: str | None = None) -> YOLO:
        """Load and cache the requested YOLO model variant."""
        target = model_path or self.model_path
        resolved_path = Path(target)
        if not resolved_path.is_absolute():
            resolved_path = BACKEND_DIR / target

        with self._lock:
            if target in self._model_cache:
                self._model = self._model_cache[target]
                self.model_path = target
                return self._model

            model = YOLO(str(resolved_path))
            self._warmup(model)
            self._model_cache[target] = model
            self._model = model
            self.model_path = target
            return model

    def detect_from_bytes(
        self,
        image_bytes: bytes,
        confidence: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
    ) -> dict[str, Any]:
        """Decode image bytes and run YOLO object detection."""
        if not image_bytes:
            raise ValueError("Empty image payload received.")

        if self._model is None:
            raise RuntimeError("YOLO model is not initialized.")

        np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(
                "Unable to decode image bytes. Ensure a valid JPEG or PNG image is provided."
            )

        return self.detect_frame(frame, confidence=confidence, iou=iou, imgsz=imgsz)

    def detect_frame(
        self,
        frame: np.ndarray,
        confidence: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
    ) -> dict[str, Any]:
        """Run YOLO inference on a BGR OpenCV frame and return structured results."""
        if self._model is None:
            raise RuntimeError("YOLO model is not initialized.")

        conf_threshold = (
            self.default_confidence if confidence is None else float(confidence)
        )
        conf_threshold = max(0.05, min(0.99, conf_threshold))

        iou_threshold = self.default_iou if iou is None else float(iou)
        iou_threshold = max(0.1, min(0.95, iou_threshold))

        infer_size = self.default_imgsz if imgsz is None else int(imgsz)
        infer_size = max(160, min(1280, infer_size))

        height, width = frame.shape[:2]
        processed_frame, frame_quality = analyze_and_preprocess_frame(frame)

        start_time = time.perf_counter()
        with self._lock:
            with torch.inference_mode():
                results = self._model.predict(
                    source=processed_frame,
                    conf=conf_threshold,
                    iou=iou_threshold,
                    imgsz=infer_size,
                    device=self.device,
                    half=self.use_half,
                    verbose=False,
                )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        inference_fps = round(1000.0 / elapsed_ms, 2) if elapsed_ms > 0 else 0.0

        detections: list[dict[str, Any]] = []
        category_counter: Counter[str] = Counter()

        if results:
            result = results[0]
            names = result.names or self._model.names
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    class_id = int(box.cls[0].item())
                    conf_score = round(float(box.conf[0].item()), 4)
                    x1, y1, x2, y2 = [round(float(v), 2) for v in box.xyxy[0].tolist()]
                    class_name = str(names.get(class_id, f"class_{class_id}"))

                    detections.append(
                        {
                            "class_id": class_id,
                            "class_name": class_name,
                            "confidence": conf_score,
                            "bbox": {
                                "x1": x1,
                                "y1": y1,
                                "x2": x2,
                                "y2": y2,
                            },
                        }
                    )
                    category_counter[class_name] += 1

        with self._lock:
            self._frames_processed += 1
            self._total_detected_objects += len(detections)
            self._processing_ms_sum += elapsed_ms
            if self._min_processing_ms is None or elapsed_ms < self._min_processing_ms:
                self._min_processing_ms = elapsed_ms
            if self._max_processing_ms is None or elapsed_ms > self._max_processing_ms:
                self._max_processing_ms = elapsed_ms
            for item in detections:
                self._confidence_sum += item["confidence"]
                self._confidence_count += 1
            for cat_name, cnt in category_counter.items():
                if cnt > self._max_category_counts[cat_name]:
                    self._max_category_counts[cat_name] = cnt

        return {
            "detections": detections,
            "total_count": len(detections),
            "category_counts": dict(category_counter),
            "processing_time_ms": elapsed_ms,
            "inference_fps": inference_fps,
            "image_width": width,
            "image_height": height,
            "model": self.model_path,
            "confidence_threshold": conf_threshold,
            "iou_threshold": iou_threshold,
            "imgsz": infer_size,
            "frame_quality": frame_quality,
        }
