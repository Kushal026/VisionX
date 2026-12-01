from collections import Counter
import logging
from threading import Lock
import time
from typing import Any

import cv2
import numpy as np
import torch

from app.services.model_loader import ModelLoader
from app.services.preprocessing import analyze_and_preprocess_frame

logger = logging.getLogger("visionx.detector")


class ObjectDetector:
    """Thread-safe object detector supporting YOLO, YOLO-World, and YOLOE via ModelLoader."""

    def __init__(
        self,
        model_loader: ModelLoader | None = None,
        model_path: str = "yoloe-11s-seg.pt",
        default_confidence: float = 0.25,
        classification_confidence_threshold: float = 0.38,
        default_iou: float = 0.50,
        default_imgsz: int = 640,
        agnostic_nms: bool = True,
    ):
        self.loader = model_loader or ModelLoader(initial_model=model_path)
        self.default_confidence = default_confidence
        self.classification_confidence_threshold = classification_confidence_threshold
        self.default_iou = default_iou
        self.default_imgsz = default_imgsz
        self.agnostic_nms = agnostic_nms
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

    @property
    def model_path(self) -> str:
        return self.loader.active_model_name

    @property
    def device(self) -> str:
        return self.loader.device

    @property
    def use_half(self) -> bool:
        return self.loader.use_half

    @property
    def is_loaded(self) -> bool:
        return self.loader.is_loaded

    def get_model(self) -> Any:
        return self.loader.get_model()

    def load_model(self, model_path: str | None = None, prompts: list[str] | None = None) -> Any:
        model = self.loader.load(model_name=model_path, prompts=prompts)
        spec = self.loader.active_spec
        self.default_confidence = spec.default_conf
        self.default_iou = spec.default_iou
        self.default_imgsz = spec.default_imgsz
        self.agnostic_nms = spec.agnostic_nms
        return model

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

    def detect_from_bytes(
        self,
        image_bytes: bytes,
        confidence: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
        augment: bool = False,
    ) -> dict[str, Any]:
        """Decode image bytes and run object detection."""
        if not image_bytes:
            raise ValueError("Empty image payload received.")

        if not self.loader.is_loaded:
            raise RuntimeError("Detection model is not initialized.")

        np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(
                "Unable to decode image bytes. Ensure a valid JPEG or PNG image is provided."
            )

        return self.detect_frame(
            frame, confidence=confidence, iou=iou, imgsz=imgsz, augment=augment
        )

    def detect_frame(
        self,
        frame: np.ndarray,
        confidence: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
        augment: bool = False,
    ) -> dict[str, Any]:
        """Run inference on a BGR OpenCV frame and return structured results."""
        model = self.loader.get_model()
        if model is None:
            raise RuntimeError("Detection model is not initialized.")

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
                try:
                    results = model.predict(
                        source=processed_frame,
                        conf=conf_threshold,
                        iou=iou_threshold,
                        imgsz=infer_size,
                        agnostic_nms=self.agnostic_nms,
                        augment=augment,
                        device=self.loader.device,
                        half=self.loader.use_half,
                        verbose=False,
                    )
                except RuntimeError:
                    if self.loader.use_half:
                        self.loader.use_half = False
                        results = model.predict(
                            source=processed_frame,
                            conf=conf_threshold,
                            iou=iou_threshold,
                            imgsz=infer_size,
                            agnostic_nms=self.agnostic_nms,
                            augment=augment,
                            device=self.loader.device,
                            half=False,
                            verbose=False,
                        )
                    else:
                        raise

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        inference_fps = round(1000.0 / elapsed_ms, 2) if elapsed_ms > 0 else 0.0

        detections: list[dict[str, Any]] = []
        category_counter: Counter[str] = Counter()

        if results:
            result = results[0]
            names = result.names or model.names
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    class_id = int(box.cls[0].item())
                    conf_score = round(float(box.conf[0].item()), 4)
                    x1, y1, x2, y2 = [round(float(v), 2) for v in box.xyxy[0].tolist()]

                    raw_class_name: str | None = None
                    if isinstance(names, dict):
                        raw_class_name = names.get(class_id)
                        if raw_class_name is None:
                            raw_class_name = names.get(str(class_id))
                    elif isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
                        raw_class_name = names[class_id]

                    logger.debug(
                        "RAW_PREDICTION class_id=%d class_name=%s conf=%.4f bbox=[%.1f, %.1f, %.1f, %.1f]",
                        class_id,
                        raw_class_name,
                        conf_score,
                        x1,
                        y1,
                        x2,
                        y2,
                    )

                    # Preserve every valid mapped class prediction; only use
                    # "unrecognized" if class_id is genuinely unmapped.
                    if not raw_class_name:
                        class_name = "unrecognized"
                        resolved_class_id = -1
                    else:
                        class_name = str(raw_class_name)
                        resolved_class_id = class_id

                    detections.append(
                        {
                            "class_id": resolved_class_id,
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
            "model": self.loader.active_model_name,
            "family": self.loader.active_spec.family,
            "device": self.loader.device,
            "confidence_threshold": conf_threshold,
            "iou_threshold": iou_threshold,
            "imgsz": infer_size,
            "frame_quality": frame_quality,
        }
