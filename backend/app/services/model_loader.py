from dataclasses import dataclass
import gc
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO, YOLOE, YOLOWorld

from app.services.hardware import detect_hardware_profile

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent

DEFAULT_EVERYDAY_VOCABULARY: list[str] = [
    # People & wearable everyday items
    "person",
    "eyeglasses",
    "sunglasses",
    "watch",
    "backpack",
    "wallet",
    "keys",
    # Stationery & desk items (separate labels for visually similar objects)
    "pen",
    "pencil",
    "marker",
    "highlighter",
    "toothbrush",
    "ruler",
    "eraser",
    "pencil sharpener",
    "stapler",
    "calculator",
    "notebook",
    "book",
    "scissors",
    # Electronics & accessories
    "cell phone",
    "remote control",
    "laptop",
    "tablet",
    "keyboard",
    "computer mouse",
    "monitor",
    "headphones",
    "earphones",
    "charger",
    "usb cable",
    "power bank",
    # Kitchen & drinkware
    "water bottle",
    "coffee cup",
    "mug",
    "glass",
    "bowl",
    "plate",
    "spoon",
    "fork",
    "knife",
    # Furniture & room objects
    "chair",
    "desk lamp",
    "clock",
]


@dataclass(frozen=True)
class ModelSpec:
    model_name: str
    family: str  # "yolo" | "yoloworld" | "yoloe"
    label: str
    supports_open_vocab: bool
    default_conf: float
    default_iou: float
    default_imgsz: int
    agnostic_nms: bool


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "yoloe-11s-seg.pt": ModelSpec(
        model_name="yoloe-11s-seg.pt",
        family="yoloe",
        label="YOLOE-11s (Open-Vocabulary Everyday Objects — Recommended)",
        supports_open_vocab=True,
        default_conf=0.25,
        default_iou=0.50,
        default_imgsz=640,
        agnostic_nms=True,
    ),
    "yolov8s-worldv2.pt": ModelSpec(
        model_name="yolov8s-worldv2.pt",
        family="yoloworld",
        label="YOLO-World v2s (Open-Vocabulary Text Prompts)",
        supports_open_vocab=True,
        default_conf=0.20,
        default_iou=0.50,
        default_imgsz=640,
        agnostic_nms=False,
    ),
    "yolo26s.pt": ModelSpec(
        model_name="yolo26s.pt",
        family="yolo",
        label="YOLO26s (Fastest Conventional 80-Class)",
        supports_open_vocab=False,
        default_conf=0.25,
        default_iou=0.50,
        default_imgsz=640,
        agnostic_nms=True,
    ),
    "yolo11s.pt": ModelSpec(
        model_name="yolo11s.pt",
        family="yolo",
        label="YOLO11s (Balanced Conventional 80-Class)",
        supports_open_vocab=False,
        default_conf=0.25,
        default_iou=0.50,
        default_imgsz=640,
        agnostic_nms=True,
    ),
    "yolo11m.pt": ModelSpec(
        model_name="yolo11m.pt",
        family="yolo",
        label="YOLO11m (High-Accuracy Conventional 80-Class)",
        supports_open_vocab=False,
        default_conf=0.25,
        default_iou=0.50,
        default_imgsz=640,
        agnostic_nms=True,
    ),
    "weights/visionx_custom_best.pt": ModelSpec(
        model_name="weights/visionx_custom_best.pt",
        family="yolo",
        label="VisionX 612-Class Custom Model (visionx_custom_best.pt)",
        supports_open_vocab=False,
        default_conf=0.25,
        default_iou=0.50,
        default_imgsz=640,
        agnostic_nms=True,
    ),
    "weights/visionx_custom_best.onnx": ModelSpec(
        model_name="weights/visionx_custom_best.onnx",
        family="yolo",
        label="VisionX 612-Class ONNX Runtime Model",
        supports_open_vocab=False,
        default_conf=0.25,
        default_iou=0.50,
        default_imgsz=640,
        agnostic_nms=True,
    ),
}


class ModelLoader:
    """
    Centralized, thread-safe YOLO / YOLO-World / YOLOE loader.
    Keeps only one heavy model active in memory at a time, warms it up
    before inference, and manages CPU/CUDA + safe FP16 execution.
    """

    def __init__(
        self,
        initial_model: str = "yoloe-11s-seg.pt",
        prompts: list[str] | None = None,
    ):
        self._lock = Lock()
        self.hardware = detect_hardware_profile()
        self.device: str = self.hardware["device"]
        self.use_half: bool = self.hardware["fp16_supported"]
        self.active_model_name: str = initial_model
        self.active_spec: ModelSpec = MODEL_REGISTRY.get(
            initial_model, MODEL_REGISTRY["yoloe-11s-seg.pt"]
        )
        self.prompts: list[str] = list(prompts or DEFAULT_EVERYDAY_VOCABULARY)
        self._model: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def get_model(self) -> Any:
        return self._model

    def _resolve_checkpoint(self, model_name: str) -> str:
        path = Path(model_name)
        if not path.is_absolute():
            path = BACKEND_DIR / model_name
        return str(path)

    def _apply_prompts(self, model: Any, spec: ModelSpec, classes: list[str]) -> None:
        if not spec.supports_open_vocab or not classes:
            return
        if spec.family == "yoloworld":
            model.set_classes(classes)
        elif spec.family == "yoloe":
            embeddings = model.get_text_pe(classes)
            model.set_classes(classes, embeddings)

    def _warmup(self, model: Any, imgsz: int) -> None:
        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        with torch.inference_mode():
            try:
                model.predict(
                    source=dummy,
                    imgsz=imgsz,
                    conf=0.25,
                    device=self.device,
                    half=self.use_half,
                    verbose=False,
                )
            except RuntimeError:
                # Fall back to FP32 if CUDA FP16 is unsupported on this GPU
                if self.use_half:
                    self.use_half = False
                    model.predict(
                        source=dummy,
                        imgsz=imgsz,
                        conf=0.25,
                        device=self.device,
                        half=False,
                        verbose=False,
                    )
                else:
                    raise

    def load(
        self,
        model_name: str | None = None,
        prompts: list[str] | None = None,
    ) -> Any:
        """Load the requested model once, releasing any previous heavy checkpoint."""
        target = model_name or self.active_model_name
        if target not in MODEL_REGISTRY:
            raise ValueError(
                f"Unsupported model '{target}'. Allowed: {list(MODEL_REGISTRY.keys())}"
            )

        spec = MODEL_REGISTRY[target]
        with self._lock:
            if prompts is not None:
                cleaned = [p.strip() for p in prompts if p and p.strip()]
                if cleaned:
                    self.prompts = cleaned

            # Reuse already-loaded model if switching only prompts
            if self._model is not None and target == self.active_model_name:
                if spec.supports_open_vocab and prompts is not None:
                    self._apply_prompts(self._model, spec, self.prompts)
                return self._model

            # Evict previous heavy model from memory before loading the new one
            if self._model is not None:
                del self._model
                self._model = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            ckpt_path = self._resolve_checkpoint(target)
            if spec.family == "yoloworld":
                model = YOLOWorld(ckpt_path)
            elif spec.family == "yoloe":
                model = YOLOE(ckpt_path)
            else:
                model = YOLO(ckpt_path)

            self._apply_prompts(model, spec, self.prompts)
            self._warmup(model, spec.default_imgsz)

            self._model = model
            self.active_model_name = target
            self.active_spec = spec
            return self._model

    def update_prompts(self, prompts: list[str]) -> list[str]:
        """Update open-vocabulary text prompts on the active model if supported."""
        cleaned = [p.strip() for p in prompts if p and p.strip()]
        if not cleaned:
            raise ValueError("Prompt vocabulary cannot be empty.")

        with self._lock:
            self.prompts = cleaned
            if self._model is not None and self.active_spec.supports_open_vocab:
                self._apply_prompts(self._model, self.active_spec, self.prompts)
        return self.prompts
