import os
from typing import Any
import torch


def detect_hardware_profile() -> dict[str, Any]:
    """
    Automatically detect available compute providers (CUDA, MPS, ONNX Runtime, CPU)
    and compute safe adaptive inference defaults without hardcoding device specs.
    """
    cuda_available = torch.cuda.is_available()
    mps_available = bool(
        getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    )

    onnx_providers: list[str] = []
    try:
        import onnxruntime as ort  # type: ignore

        onnx_providers = ort.get_available_providers()
    except Exception:
        onnx_providers = []

    cpu_count = os.cpu_count() or 2

    if cuda_available:
        device = "cuda:0"
        provider = "cuda"
        fp16_supported = True
        recommended_imgsz = 640
        device_name = torch.cuda.get_device_name(0)
    elif mps_available:
        device = "mps"
        provider = "mps"
        fp16_supported = False
        recommended_imgsz = 640
        device_name = "Apple MPS"
    else:
        device = "cpu"
        provider = "cpu"
        fp16_supported = False
        recommended_imgsz = 640
        device_name = f"CPU ({cpu_count} logical cores)"
        # Tune PyTorch intra-op threads for responsive CPU FP32 inference
        torch.set_num_threads(max(1, min(8, cpu_count // 2)))

    return {
        "device": device,
        "provider": provider,
        "device_name": device_name,
        "cuda_available": cuda_available,
        "mps_available": mps_available,
        "fp16_supported": fp16_supported,
        "onnx_providers": onnx_providers,
        "recommended_imgsz": recommended_imgsz,
        "cpu_cores": cpu_count,
    }
