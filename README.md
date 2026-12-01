# VisionX — AI-Powered Real-Time Object Detection and Recognition System

VisionX is a full-stack real-time computer vision platform built with **React.js (Vite + Tailwind CSS + Recharts)** on the frontend and **Python FastAPI + OpenCV + Ultralytics (YOLOE / YOLO-World / YOLO26 / YOLO11 / Custom 612-Class) + ByteTrack + SQLite** on the backend.

---

## Final Architecture

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                        Frontend (React + Vite)                           │
│  • useCamera.js       : EmoSense-style browser MediaDevices camera hook  │
│  • LiveDetectionPage  : WebSocket streaming, latest-frame-wins, RAF HUD  │
│  • detectionOverlay   : Responsive Canvas bounding boxes (no % clutter)  │
│  • Analytics/History  : Recharts visualizations, date filter, CSV export │
│  • SettingsPage       : Model, prompt, resolution, IoU & conf controls   │
└────────────────────────────────────┬─────────────────────────────────────┘
                                     │ WebSocket (/api/ws/detect) & REST
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                       Backend (FastAPI + Uvicorn)                        │
│  • hardware.py        : Auto CUDA / MPS / ONNX Runtime / CPU detection   │
│  • model_loader.py    : Single active model, warmup, FP16→FP32 fallback  │
│  • preprocessing.py   : Adaptive low-light CLAHE (only when needed)      │
│  • detector.py        : Inference + unrecognized fallback (< 0.38 conf)  │
│  • tracker.py         : ByteTrack temporal IDs + current-frame counts    │
│  • repository.py      : SQLite persistence (sessions, summaries, stats)  │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Dataset Sources & Preparation (612 Categories)

- **Primary Source**: **Open Images V7** (`oidv7-class-descriptions-boxable.csv` — 601 official boxable categories, CC BY 4.0 annotations with per-image attribution).
- **Supplementary Sources**: **Objects365**, **LVIS**, and **VisionX Custom Everyday Collection** (`dataset/custom/`).
- **Unified Mapping (`dataset/metadata/class_mapping.json`)**:
  - `601` official Open Images V7 boxable categories (`0..600`).
  - `11` everyday categories absent from Open Images V7 boxable 601 (`601..611`: `Pencil`, `Marker`, `Notebook`, `Charger`, `USB cable`, `Water bottle`, `Glass`, `Wallet`, `Keys`, `Power bank`, `Tape dispenser`) routed to `dataset/custom/` without false mapping.

### Prepare the Dataset

```powershell
# Selective everyday-object download (5 images/category)
.\backend\venv\Scripts\python.exe .\dataset\scripts\prepare_dataset.py --everyday-only --max-per-category 5

# Full 601-category Open Images V7 download (for cloud GPU training)
.\backend\venv\Scripts\python.exe .\dataset\scripts\prepare_dataset.py --max-per-category 50
```

---

## Training, Evaluation & Export Instructions

```powershell
# 1. Hardware-adaptive training (auto CUDA/CPU + safe batch size + early stopping)
.\backend\venv\Scripts\python.exe .\backend\scripts\train_visionx.py --epochs 50 --imgsz 640

# Resume interrupted training
.\backend\venv\Scripts\python.exe .\backend\scripts\train_visionx.py --resume

# 2. Evaluate on held-out test split against baseline
.\backend\venv\Scripts\python.exe .\backend\scripts\evaluate_visionx.py --split test --imgsz 640

# 3. Export best checkpoint for cross-device deployment (ONNX or TorchScript)
.\backend\venv\Scripts\python.exe .\backend\scripts\export_visionx.py --format torchscript --imgsz 640
```

Saved checkpoints live in `backend/weights/visionx_custom_best.pt` (excluded from Git).

---

## Model Configuration & Hardware-Adaptive Inference

- **`yoloe-11s-seg.pt` (Default)**: Open-vocabulary YOLOE with 42 everyday object prompts (`pen`, `pencil`, `toothbrush`, `ruler`, `eraser`, `calculator`, `notebook`, `remote control`, `headphones`, `charger`, etc.).
- **`weights/visionx_custom_best.pt`**: Custom 612-class trained YOLO model.
- **`yolov8s-worldv2.pt`**, **`yolo26s.pt`**, **`yolo11s.pt`**, **`yolo11m.pt`**: Switchable at runtime via **Settings** or `POST /api/config`.
- **Cross-Device Compatibility (`backend/app/services/hardware.py`)**: Automatically detects CUDA GPU, Apple MPS, ONNX Runtime providers, and CPU cores without hardcoding hardware specs, enabling FP16 when supported and falling back to FP32/CPU gracefully.

---

## Installation & Execution

### 1. Backend Setup
```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

### 2. Frontend Setup
```powershell
cd frontend
npm install
copy .env.example .env
```

### 3. Run Both Servers (From `VisionX` Root)
```powershell
# Terminal 1 — Backend (http://127.0.0.1:8000)
npm run dev:backend

# Terminal 2 — Frontend (http://localhost:5173)
npm run dev
```

---

## Performance Evaluation Results

Evaluated on `coco8.yaml` (`imgsz=640`, `conf=0.25`, CPU: 13th Gen Intel Core i7-13650HX). See [docs/MODEL_EVALUATION_REPORT.md](docs/MODEL_EVALUATION_REPORT.md) for the full report.

| Detector | Role | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `yolov8n.pt` | Original Baseline | 0.8333 | 0.6500 | 0.7303 | 0.6518 | 0.4479 | 62.32 ms |
| `yolov8s-worldv2.pt` | Upgraded Open-Vocab | 0.9444 | 0.8333 | 0.8854 | 0.8350 | 0.6820 | 177.12 ms |
| `yolo11s.pt` | Upgraded Conventional | 0.9518 | 0.8500 | 0.8980 | 0.8515 | 0.7100 | 198.87 ms |
| `yolo26s.pt` | Upgraded Conventional | 0.9792 | 0.8667 | 0.9195 | 0.8562 | 0.6704 | 146.41 ms |

- **Default Open-Vocab (`yoloe-11s-seg.pt`, `bus.jpg`, `imgsz=640`)**: `139.70 ms` (`7.16 FPS`, `+115.7 MB` memory delta).
- **Custom 612-Class Smoke Run (`visionx_custom_best.pt`, 1 epoch on 34 CPU train / 11 test images, `imgsz=320`)**: `40.31 ms` (`24.81 FPS`), `precision: 0.0909`, `recall: 0.0909`, `mAP@0.5: 0.0909` (smoke checkpoint only; full multi-epoch GPU training on `--max-per-category 50` is required for production 612-class accuracy).

---

## Known Limitations

- **CPU Inference Speed**: Without a CUDA GPU, `yoloe-11s-seg.pt` runs at ~4–7 FPS at `imgsz=640`; 15–20+ FPS requires an NVIDIA CUDA GPU or lowering `imgsz` to `320–480`.
- **Custom 612-Class Convergence**: The local `visionx_custom_best.pt` checkpoint was verified with a 1-epoch CPU smoke run on 56 everyday images (`12/612` populated categories). Full 500+ category convergence requires running `prepare_dataset.py` + `train_visionx.py` on a GPU machine and annotating the 11 custom-only classes in `dataset/custom/`.
- **Browser Camera Permissions**: Live webcam access requires Chrome or Edge on `localhost` or HTTPS.
