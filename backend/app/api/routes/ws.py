import asyncio
import json
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter(tags=["WebSocket Detection"])


@router.websocket("/ws/detect")
async def websocket_detect(websocket: WebSocket) -> None:
    """
    Continuous low-latency WebSocket endpoint for live frame detection.
    Clients send JSON config messages or raw JPEG bytes and receive
    structured detection + current-frame category counts.
    """
    await websocket.accept()
    detector = getattr(websocket.app.state, "detector", None)

    confidence: float | None = None
    iou: float | None = None
    imgsz: int | None = None

    try:
        while True:
            message = await websocket.receive()

            if "text" in message and message["text"] is not None:
                try:
                    payload = json.loads(message["text"])
                    if "confidence" in payload and payload["confidence"] is not None:
                        confidence = float(payload["confidence"])
                    if "iou" in payload and payload["iou"] is not None:
                        iou = float(payload["iou"])
                    if "imgsz" in payload and payload["imgsz"] is not None:
                        imgsz = int(payload["imgsz"])
                except (ValueError, TypeError):
                    await websocket.send_json({"error": "Invalid config message."})
                continue

            frame_bytes = message.get("bytes")
            if not frame_bytes:
                continue

            if detector is None or not detector.is_loaded:
                await websocket.send_json(
                    {"error": "Object detection model is not initialized."}
                )
                continue

            try:
                result = await asyncio.to_thread(
                    detector.detect_from_bytes,
                    frame_bytes,
                    confidence,
                    iou,
                    imgsz,
                )
                await websocket.send_json(result)
            except ValueError as exc:
                await websocket.send_json({"error": str(exc)})
            except Exception as exc:
                await websocket.send_json({"error": f"Inference failed: {exc}"})
    except WebSocketDisconnect:
        return
