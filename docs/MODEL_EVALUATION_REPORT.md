# VisionX — Model Evaluation Report

## 1. Test Environment & Dataset

- **Hardware**: 13th Gen Intel Core i7-13650HX (CPU-only, `CUDA available: False`, `torch-2.15.0+cpu`)
- **Runtime**: Python `3.13.2`, Ultralytics `8.4.223`, OpenCV `4.11.0`
- **Labeled Ground-Truth Dataset**: `coco8.yaml` (4 validation images, 17 labeled instances, `imgsz=640`, `conf=0.25`)
- **Single-Image Benchmark**: Ultralytics `bus.jpg` (`imgsz=640`, `conf=0.25`)

---

## 2. Original Detector vs. Upgraded Detectors (`coco8.yaml`)

| Detector | Role | `iou` | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Latency | Throughput |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `yolov8n.pt` | Original Baseline | 0.45 | 0.8333 | 0.6500 | 0.7303 | 0.6518 | 0.4479 | 62.32 ms | 16.05 FPS |
| `yolov8s-worldv2.pt` | Upgraded Open-Vocab | 0.50 | 0.9444 | 0.8333 | 0.8854 | 0.8350 | 0.6820 | 177.12 ms | 5.65 FPS |
| `yolo11s.pt` | Upgraded Conventional | 0.50 | 0.9518 | 0.8500 | 0.8980 | 0.8515 | **0.7100** | 198.87 ms | 5.03 FPS |
| `yolo26s.pt` | Upgraded Conventional | 0.50 | **0.9792** | **0.8667** | **0.9195** | **0.8562** | 0.6704 | 146.41 ms | 6.83 FPS |

### Improvement Over Original Baseline (`yolov8n.pt`)
- **Precision**: `+0.1111` (`yolov8s-worldv2.pt`), `+0.1185` (`yolo11s.pt`), `+0.1459` (`yolo26s.pt`)
- **Recall**: `+0.1833` (`yolov8s-worldv2.pt`), `+0.2000` (`yolo11s.pt`), `+0.2167` (`yolo26s.pt`)
- **mAP@0.5**: `+0.1832` (`yolov8s-worldv2.pt`), `+0.1997` (`yolo11s.pt`), `+0.2044` (`yolo26s.pt`)
- **mAP@0.5:0.95**: `+0.2341` (`yolov8s-worldv2.pt`), `+0.2621` (`yolo11s.pt`), `+0.2225` (`yolo26s.pt`)

---

## 3. Single-Image Latency, Memory & Open-Vocabulary Comparison (`bus.jpg`)

| Model | Family | Load Time | Inference Latency | Throughput | Memory Delta | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`yoloe-11s-seg.pt` (Default)** | **YOLOE (Open-Vocab)** | **851.7 ms** | **139.70 ms** | **7.16 FPS** | **+115.7 MB** | 42-class everyday vocabulary; `-seg` checkpoint cannot run box-only `coco8.yaml` `val()` without polygon labels |
| `yolov8s-worldv2.pt` | YOLO-World (Open-Vocab) | 2349.2 ms | 136.95 ms | 7.30 FPS | +160.0 MB | Requires CLIP text encoder initialization |
| `yolo26s.pt` | YOLO26 (80-Class) | 38.2 ms | 88.05 ms | 11.36 FPS | +46.8 MB | Fastest 80-class COCO detector |
| `yolo11s.pt` | YOLO11 (80-Class) | 36.6 ms | 133.26 ms | 7.50 FPS | +241.9 MB | Strong 80-class accuracy |
| `yolo11m.pt` | YOLO11 (80-Class) | 54.7 ms | 245.97 ms | 4.07 FPS | +240.8 MB | Highest 80-class accuracy (`0.9670` mAP@0.5), slower on CPU |

---

## 4. Inference Resolution Sweep (`yolo11s.pt`, `coco8.yaml`, `conf=0.25`)

| `imgsz` | `iou` | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Latency | Throughput |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | 0.55 | 0.9518 | 0.8500 | 0.8980 | 0.8515 | 0.7100 | 145.09 ms | 6.89 FPS |
| 768 | 0.55 | 0.8796 | 0.8667 | 0.8731 | 0.8594 | 0.6531 | 177.94 ms | 5.62 FPS |
| 960 | 0.55 | 0.8889 | 0.8333 | 0.8602 | 0.8322 | 0.6352 | 264.63 ms | 3.78 FPS |

---

## 5. Preprocessing & Unrecognized-Object Fallback Verification

- **Normal-light image (`bus.jpg`, `brightness: 116.4, contrast: 68.0`)**: `low_light_enhanced: False` (no unnecessary CLAHE).
- **Well-lit uniform wall (`brightness: 210.0, contrast: 0.0`)**: `low_light_enhanced: False` (CLAHE skipped).
- **Darkened image (`brightness: 25.1, contrast: 14.9`)**: `low_light_enhanced: True` (LAB CLAHE applied).
- **Unrecognized Fallback (`classification_confidence_threshold = 0.38`)**: Detections localized above `0.25` but below `0.38` are labeled `unrecognized` (`class_id: -1`) instead of forcing a wrong class name.

---

## 6. Known Limitations

1. **CPU Throughput**: Without a CUDA GPU, `yoloe-11s-seg.pt` runs at ~`4–7 FPS` at `imgsz=640`; achieving `15–20 FPS` requires an NVIDIA CUDA GPU or lowering `imgsz` to `320–480`.
2. **Everyday-Object Custom Validation**: `dataset/images/val/` currently awaits user-provided labeled images for custom classes (`pen`, `pencil`, `toothbrush`, `calculator`, etc.); run `backend/scripts/evaluate_custom.py` after training with `backend/scripts/train_custom.py`.
3. **Zero-Shot Open-Vocabulary Boundaries**: Open-vocabulary models (`YOLOE`, `YOLO-World`) do not guarantee 100% separation between visually near-identical objects under heavy motion blur or poor lighting; custom fine-tuning via `train_custom.py` is recommended for domain-specific accuracy.
