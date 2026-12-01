from collections import Counter
from threading import Lock
import time
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from app.services.preprocessing import analyze_and_preprocess_frame


class ObjectTracker:
    """Thread-safe ByteTrack object tracker and unique-object counter."""

    def __init__(
        self,
        model: YOLO | None = None,
        model_path: str = "yolo11s.pt",
        default_confidence: float = 0.25,
        default_iou: float = 0.45,
        default_imgsz: int = 640,
        max_track_age_seconds: float = 5.0,
    ):
        self.model_path = model_path
        self.default_confidence = default_confidence
        self.default_iou = default_iou
        self.default_imgsz = default_imgsz
        self.max_track_age_seconds = max_track_age_seconds
        self.device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.use_half: bool = torch.cuda.is_available()
        self._model: YOLO | None = model
        self._lock = Lock()

        # Tracking state
        self._active_tracks: dict[int, dict[str, Any]] = {}
        self._counted_ids: dict[int, str] = {}
        self._cumulative_category_counts: Counter[str] = Counter()

        # Session telemetry accumulators
        self._frames_processed: int = 0
        self._total_detected_objects: int = 0
        self._confidence_sum: float = 0.0
        self._confidence_count: int = 0
        self._processing_ms_sum: float = 0.0
        self._min_processing_ms: float | None = None
        self._max_processing_ms: float | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def set_model(self, model: YOLO, model_path: str | None = None) -> None:
        """Attach an already-initialized YOLO model and reset predictor state."""
        with self._lock:
            self._model = model
            if model_path:
                self.model_path = model_path
            if self._model is not None:
                self._model.predictor = None

    def reset(self) -> None:
        """Reset tracker state, ByteTrack IDs, and session telemetry accumulators."""
        with self._lock:
            self._active_tracks.clear()
            self._counted_ids.clear()
            self._cumulative_category_counts.clear()
            self._frames_processed = 0
            self._total_detected_objects = 0
            self._confidence_sum = 0.0
            self._confidence_count = 0
            self._processing_ms_sum = 0.0
            self._min_processing_ms = None
            self._max_processing_ms = None
            if self._model is not None:
                self._model.predictor = None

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
            return {
                "total_detected_objects": self._total_detected_objects,
                "unique_tracked_objects": len(self._counted_ids),
                "avg_confidence": avg_conf,
                "avg_fps": avg_fps,
                "avg_processing_ms": avg_ms,
                "min_processing_ms": round(self._min_processing_ms or 0.0, 2),
                "max_processing_ms": round(self._max_processing_ms or 0.0, 2),
                "frames_processed": frames,
                "category_counts": dict(self._cumulative_category_counts),
            }

    def _prune_expired_tracks(self, now_ts: float) -> list[int]:
        """Remove tracks that have been missing longer than max_track_age_seconds."""
        expired_ids = [
            tid
            for tid, info in self._active_tracks.items()
            if (now_ts - info["last_seen_at"]) > self.max_track_age_seconds
        ]
        for tid in expired_ids:
            del self._active_tracks[tid]
        return expired_ids

    def track_from_bytes(
        self,
        image_bytes: bytes,
        confidence: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
    ) -> dict[str, Any]:
        """Decode image bytes and run YOLO + ByteTrack tracking."""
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

        return self.track_frame(frame, confidence=confidence, iou=iou, imgsz=imgsz)

    def track_frame(
        self,
        frame: np.ndarray,
        confidence: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
    ) -> dict[str, Any]:
        """Run YOLO + ByteTrack on a BGR frame and update unique object counts."""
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
        now_ts = time.time()

        detections: list[dict[str, Any]] = []
        active_category_counter: Counter[str] = Counter()

        with self._lock:
            with torch.inference_mode():
                results = self._model.track(
                    source=processed_frame,
                    conf=conf_threshold,
                    iou=iou_threshold,
                    imgsz=infer_size,
                    device=self.device,
                    half=self.use_half,
                    tracker="bytetrack.yaml",
                    persist=True,
                    verbose=False,
                )

            if results:
                result = results[0]
                names = result.names or self._model.names
                boxes = result.boxes

                if boxes is not None and len(boxes) > 0:
                    has_ids = boxes.id is not None
                    for idx, box in enumerate(boxes):
                        class_id = int(box.cls[0].item())
                        conf_score = round(float(box.conf[0].item()), 4)
                        x1, y1, x2, y2 = [
                            round(float(v), 2) for v in box.xyxy[0].tolist()
                        ]
                        class_name = str(names.get(class_id, f"class_{class_id}"))
                        track_id = (
                            int(boxes.id[idx].item())
                            if has_ids and boxes.id[idx] is not None
                            else None
                        )

                        detections.append(
                            {
                                "track_id": track_id,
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
                        active_category_counter[class_name] += 1

                        if track_id is not None:
                            existing = self._active_tracks.get(track_id)
                            self._active_tracks[track_id] = {
                                "track_id": track_id,
                                "class_id": class_id,
                                "class_name": class_name,
                                "confidence": conf_score,
                                "first_seen_at": (
                                    existing["first_seen_at"] if existing else now_ts
                                ),
                                "last_seen_at": now_ts,
                                "frames_seen": (
                                    existing["frames_seen"] + 1 if existing else 1
                                ),
                            }

                            # Count each unique tracked object once per session
                            if track_id not in self._counted_ids:
                                self._counted_ids[track_id] = class_name
                                self._cumulative_category_counts[class_name] += 1

            expired_ids = self._prune_expired_tracks(now_ts)
            active_track_count = len(self._active_tracks)
            total_unique_count = len(self._counted_ids)
            cumulative_counts = dict(self._cumulative_category_counts)
            active_tracks_summary = [
                {
                    "track_id": info["track_id"],
                    "class_name": info["class_name"],
                    "confidence": info["confidence"],
                    "frames_seen": info["frames_seen"],
                }
                for info in self._active_tracks.values()
            ]

            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
            inference_fps = round(1000.0 / elapsed_ms, 2) if elapsed_ms > 0 else 0.0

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

        return {
            "detections": detections,
            "active_count": len(detections),
            "active_track_count": active_track_count,
            "total_unique_count": total_unique_count,
            "active_category_counts": dict(active_category_counter),
            "category_counts": dict(active_category_counter),
            "session_category_counts": cumulative_counts,
            "active_tracks": active_tracks_summary,
            "expired_track_ids": expired_ids,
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
