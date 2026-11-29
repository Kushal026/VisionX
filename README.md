# VisionX — AI-Powered Real-Time Object Detection and Recognition System

VisionX is a full-stack real-time computer vision platform built with **React.js (Vite + Tailwind CSS)** on the frontend and **Python FastAPI + OpenCV + Ultralytics YOLOv8 + ByteTrack + SQLite** on the backend.

## System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                        Frontend (React + Vite)                          │
│  • useCamera.js (getUserMedia, Canvas frame capture, RAF loop)          │
│  • LiveDetectionPage (Overlay Canvas, EMA box smoothing, HUD controls)  │
│  • Dashboard & Analytics (Recharts BarChart / AreaChart)                │
│  • History (Date filtering, CSV report export) & Settings               │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ HTTP / Multipart / JSON (CORS)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       Backend (FastAPI + Uvicorn)                       │
│  • /api/health    • /api/detect    • /api/track    • /api/config        │
│  • /api/sessions/*                 • /api/analytics                     │
├─────────────────────────────────────────────────────────────────────────┤
│  Services:                                                              │
│  • preprocessing.py (Brightness/contrast check + adaptive CLAHE)        │
│  • detector.py      (YOLOv8 inference, model cache, warmup)             │
│  • tracker.py       (ByteTrack IDs, unique counting, track expiration)  │
├─────────────────────────────────────────────────────────────────────────┤
│  Persistence:                                                           │
│  • database.py & repository.py → SQLite (detection_sessions,            │
│    detection_summaries, category_counts, processing_stats)              │
└─────────────────────────────────────────────────────────────────────────┘
```

## Project Structure

```text
VisionX/
├── backend/
│   ├── app/
│   │   ├── api/routes/
│   │   │   ├── analytics.py       # Sessions, history, analytics, CSV export
│   │   │   ├── config.py          # Runtime model & inference configuration
│   │   │   ├── detect.py          # Single-frame YOLO detection endpoint
│   │   │   ├── health.py          # Health-check endpoint
│   │   │   └── track.py           # ByteTrack tracking & reset endpoints
│   │   ├── core/config.py         # Application settings & CORS origins
│   │   ├── db/
│   │   │   ├── database.py        # SQLite schema & connection management
│   │   │   └── repository.py      # Separated SQLite queries & CSV export
│   │   ├── services/
│   │   │   ├── detector.py        # YOLOv8 object detector
│   │   │   ├── preprocessing.py   # Low-light & contrast frame preprocessing
│   │   │   └── tracker.py         # ByteTrack tracker & unique counter
│   │   └── main.py                # FastAPI entry point & lifespan
│   ├── scripts/
│   │   └── evaluate_models.py     # COCO8 evaluation script (P, R, F1, mAP)
│   ├── .env.example
│   ├── requirements.txt
│   └── venv/
├── frontend/
│   ├── src/
│   │   ├── components/            # Sidebar, Topbar, StatCard, SectionCard, EmptyState
│   │   ├── hooks/useCamera.js     # Reusable browser webcam hook
│   │   ├── pages/                 # Dashboard, LiveDetection, Analytics, History, Settings
│   │   ├── services/api.js        # Backend API client
│   │   ├── utils/detectionOverlay.js # Canvas bounding-box renderer & EMA smoothing
│   │   └── App.jsx
│   ├── .env.example
│   ├── package.json
│   └── vite.config.js
└── README.md
```

## Prerequisites

- **Node.js** (v18+ recommended) and **npm**
- **Python** (3.11–3.13 recommended)
- A working **webcam** (for live browser camera detection in Chrome or Edge)

## Installation & Execution

Run the backend and frontend in separate terminals.

### 1. Backend (FastAPI)

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- API Root: `http://127.0.0.1:8000/`
- Interactive Swagger Docs: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/api/health`

### 2. Frontend (React + Vite + Tailwind CSS)

```powershell
cd frontend
npm install
copy .env.example .env
npm run dev
```

- Frontend URL: `http://localhost:5173`

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Service status, SQLite health, OpenCV/Ultralytics versions, model status |
| `WS` | `/api/ws/detect` | Continuous low-latency WebSocket frame detection (JSON config + binary JPEG) |
| `POST` | `/api/detect` | Single-frame YOLO detection (`file`, `confidence`, `iou`, `imgsz`) |
| `POST` | `/api/track` | YOLO + ByteTrack tracking with persistent IDs & unique category counts |
| `POST` | `/api/track/reset` | Reset active ByteTrack IDs and session telemetry |
| `GET` | `/api/config` | Get active YOLO model, confidence, NMS IoU, and `imgsz` |
| `POST` | `/api/config` | Switch YOLO model variant (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`) and defaults |
| `POST` | `/api/sessions/start` | Start a persisted SQLite detection session |
| `POST` | `/api/sessions/{id}/end` | Finalize session and save real summary, stats, and category counts |
| `GET` | `/api/sessions` | List detection history (supports `start_date` and `end_date` `YYYY-MM-DD`) |
| `GET` | `/api/sessions/export` | Download detection history report as CSV |
| `GET` | `/api/analytics` | Aggregated totals, category distribution, and session trends |

## Model Evaluation & Optimization Results

Evaluated on the labeled `coco8.yaml` validation dataset (4 images, 17 instances, CPU: 13th Gen Intel Core i7-13650HX, `conf=0.25, iou=0.45`) using `backend/scripts/evaluate_models.py`:

| Model | `imgsz` | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Inference (ms) | Throughput (FPS) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `yolo11n.pt` | 640 | 0.6944 | 0.6500 | 0.6715 | 0.6976 | 0.5098 | 80.07 ms | 12.49 FPS |
| **`yolo11s.pt` (Default)** | **640** | **0.9518** | **0.8500** | **0.8980** | **0.9168** | **0.7669** | **144.18 ms** | **6.94 FPS** |
| `yolo11m.pt` | 640 | 0.9996 | 0.9667 | 0.9828 | 0.9772 | 0.7945 | 384.90 ms | 2.60 FPS |
| `yolo11s.pt` | 960 | 0.8889 | 0.8333 | 0.8602 | 0.8822 | 0.6748 | 319.72 ms | 3.13 FPS |

- **Hardware Selection**: On CPU-only systems, `yolo11s.pt` at `imgsz=640` provides the best balance of high accuracy (`0.9168` mAP@0.5) and responsiveness. On CUDA GPU systems, VisionX automatically enables GPU acceleration and FP16 (`half=True`), making `yolo11m.pt` and `imgsz=960` practical for real-time use.

## Supported Classes & Future Custom Training

- Pretrained models (`yolo11n/s/m`, `yolov8n/s/m`) support the **80 COCO object categories** (e.g., `person`, `cell phone`, `bottle`, `cup`, `book`, `laptop`, `keyboard`, `mouse`, `chair`, `backpack`, etc.).
- Objects outside the 80 COCO classes (e.g., ID cards, custom hardware components, specialized lab tools) are not detected by the pretrained weights.
- **Future Custom Training**: Prepare a YOLO-format labeled dataset (`custom.yaml`) and fine-tune via:
  ```powershell
  yolo detect train data=custom.yaml model=yolo11s.pt imgsz=640 epochs=50
  ```
  Then place the resulting `best.pt` in `backend/` and register it in `allowed_models` inside `backend/app/core/config.py`.
