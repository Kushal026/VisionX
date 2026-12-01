import { useCallback, useEffect, useRef, useState } from "react";
import {
  Play,
  Pause,
  Square,
  RotateCcw,
  VideoOff,
  ScanLine,
  AlertCircle,
} from "lucide-react";
import SectionCard from "../components/ui/SectionCard";
import EmptyState from "../components/ui/EmptyState";
import { FACING_USER, useCamera } from "../hooks/useCamera";
import {
  detectFrame,
  endSession,
  getDetectWebSocketUrl,
  resetTracker,
  startSession,
} from "../services/api";
import {
  getCategoryColor,
  renderDetectionOverlay,
} from "../utils/detectionOverlay";

export default function LiveDetectionPage({ settings }) {
  const [detectionResult, setDetectionResult] = useState(null);
  const [detectionError, setDetectionError] = useState(null);
  const [activeSessionId, setActiveSessionId] = useState(null);

  const inFlightRef = useRef(false);
  const lastSentAtRef = useRef(0);
  const sendStartedAtRef = useRef(0);
  const adaptiveIntervalRef = useRef(settings.frameIntervalMs || 50);
  const lastUiSyncAtRef = useRef(0);
  const lastCountKeyRef = useRef("");
  const requestSeqRef = useRef(0);
  const latestAppliedSeqRef = useRef(0);
  const latestResultRef = useRef(null);
  const abortRef = useRef(null);
  const wsRef = useRef(null);
  const wsSeqRef = useRef(0);
  const statusRef = useRef("idle");
  const sessionIdRef = useRef(null);
  const settingsRef = useRef(settings);
  settingsRef.current = settings;

  const overlayCanvasRef = useRef(null);
  const viewportContainerRef = useRef(null);
  const uploadCanvasRef = useRef(null);

  const shouldCaptureFrame = useCallback(() => {
    const now = performance.now();
    const minInterval = Math.max(
      settingsRef.current.frameIntervalMs || 50,
      adaptiveIntervalRef.current
    );
    return !inFlightRef.current && now - lastSentAtRef.current >= minInterval;
  }, []);

  const applyDetectionPayload = useCallback((data, seq) => {
    if (
      seq >= latestAppliedSeqRef.current &&
      statusRef.current === "running"
    ) {
      const now = performance.now();
      const e2eMs = sendStartedAtRef.current
        ? Math.round(now - sendStartedAtRef.current)
        : data.processing_time_ms;

      // Adapt frame interval gently to measured end-to-end latency
      adaptiveIntervalRef.current = Math.max(
        settingsRef.current.frameIntervalMs || 50,
        Math.min(350, Math.round(e2eMs * 0.85))
      );

      latestAppliedSeqRef.current = seq;
      const enriched = { ...data, e2e_latency_ms: e2eMs };
      latestResultRef.current = enriched;

      // Render bounding boxes directly on Canvas via RAF without waiting for React state
      requestAnimationFrame(() => {
        if (statusRef.current === "running" && latestResultRef.current === enriched) {
          renderDetectionOverlay(
            overlayCanvasRef.current,
            enriched.detections,
            enriched.image_width,
            enriched.image_height
          );
        }
      });

      // Avoid unnecessary React re-renders when counts are unchanged (refresh telemetry max every 400ms)
      const countKey = JSON.stringify(enriched.category_counts || {});
      if (
        countKey !== lastCountKeyRef.current ||
        now - lastUiSyncAtRef.current >= 400
      ) {
        lastCountKeyRef.current = countKey;
        lastUiSyncAtRef.current = now;
        setDetectionResult(enriched);
      }
      setDetectionError(null);
    }
  }, []);

  const redrawOverlay = useCallback(() => {
    const canvas = overlayCanvasRef.current;
    const result = latestResultRef.current;
    if (!canvas) return;

    if (statusRef.current !== "running" || !result) {
      renderDetectionOverlay(canvas, [], 0, 0);
      return;
    }

    renderDetectionOverlay(
      canvas,
      result.detections,
      result.image_width,
      result.image_height
    );
  }, []);

  const handleFrame = useCallback(
    (captureCanvas) => {
      const now = performance.now();
      const minInterval = Math.max(
        settingsRef.current.frameIntervalMs || 50,
        adaptiveIntervalRef.current
      );
      // Maximum 1 active inference request; latest-frame-wins
      if (inFlightRef.current || now - lastSentAtRef.current < minInterval) {
        return;
      }

      inFlightRef.current = true;
      lastSentAtRef.current = now;
      sendStartedAtRef.current = now;
      const seq = ++requestSeqRef.current;

      // Preserve aspect ratio and avoid aggressive downscaling for small objects
      const maxDim = Math.max(960, settingsRef.current.imgsz || 640);
      const srcW = captureCanvas.width;
      const srcH = captureCanvas.height;
      const scale = Math.min(1, maxDim / Math.max(srcW, srcH));
      const targetW = Math.max(1, Math.round(srcW * scale));
      const targetH = Math.max(1, Math.round(srcH * scale));

      if (!uploadCanvasRef.current) {
        uploadCanvasRef.current = document.createElement("canvas");
      }
      const uploadCanvas = uploadCanvasRef.current;
      if (uploadCanvas.width !== targetW || uploadCanvas.height !== targetH) {
        uploadCanvas.width = targetW;
        uploadCanvas.height = targetH;
      }
      const uploadCtx = uploadCanvas.getContext("2d");
      uploadCtx?.drawImage(captureCanvas, 0, 0, targetW, targetH);

      uploadCanvas.toBlob(
        async (blob) => {
          if (!blob) {
            inFlightRef.current = false;
            return;
          }

          const ws = wsRef.current;
          if (ws && ws.readyState === WebSocket.OPEN) {
            try {
              wsSeqRef.current = seq;
              ws.send(blob);
              return;
            } catch {
              // Fall through to HTTP if WebSocket send fails
            }
          }

          const controller = new AbortController();
          abortRef.current = controller;

          try {
            const data = await detectFrame(
              blob,
              {
                confidence: settingsRef.current.confidenceThreshold,
                iou: settingsRef.current.iouThreshold,
                imgsz: settingsRef.current.imgsz,
              },
              controller.signal
            );
            applyDetectionPayload(data, seq);
          } catch (err) {
            if (err.name !== "AbortError") {
              setDetectionError(err.message || "Detection request failed");
            }
          } finally {
            inFlightRef.current = false;
          }
        },
        "image/jpeg",
        0.85
      );
    },
    [applyDetectionPayload]
  );

  const {
    videoRef,
    status,
    error: cameraError,
    devices,
    selectedDeviceId,
    activeCameraLabel,
    dimensions,
    captureFps,
    startCamera,
    pauseCamera,
    resumeCamera,
    stopCamera,
    switchCamera,
  } = useCamera({
    resolution: settings.resolution,
    onFrame: handleFrame,
    shouldCapture: shouldCaptureFrame,
  });

  statusRef.current = status;

  // Manage WebSocket connection while live detection is running
  useEffect(() => {
    if (status !== "running") {
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
      inFlightRef.current = false;
      return undefined;
    }

    const ws = new WebSocket(getDetectWebSocketUrl());
    wsRef.current = ws;

    ws.onopen = () => {
      ws.send(
        JSON.stringify({
          confidence: settingsRef.current.confidenceThreshold,
          iou: settingsRef.current.iouThreshold,
          imgsz: settingsRef.current.imgsz,
        })
      );
    };

    ws.onmessage = (event) => {
      inFlightRef.current = false;
      try {
        const data = JSON.parse(event.data);
        if (data.error) {
          setDetectionError(data.error);
          return;
        }
        applyDetectionPayload(data, wsSeqRef.current || requestSeqRef.current);
      } catch {
        // Ignore malformed frame payload
      }
    };

    ws.onerror = () => {
      inFlightRef.current = false;
    };

    ws.onclose = () => {
      inFlightRef.current = false;
      if (wsRef.current === ws) {
        wsRef.current = null;
      }
    };

    return () => {
      ws.close();
      if (wsRef.current === ws) {
        wsRef.current = null;
      }
      inFlightRef.current = false;
    };
  }, [status, applyDetectionPayload]);

  // Sync updated inference config over active WebSocket
  useEffect(() => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(
        JSON.stringify({
          confidence: settings.confidenceThreshold,
          iou: settings.iouThreshold,
          imgsz: settings.imgsz,
        })
      );
    }
  }, [settings.confidenceThreshold, settings.iouThreshold, settings.imgsz]);

  useEffect(() => {
    const container = viewportContainerRef.current;
    if (!container || typeof ResizeObserver === "undefined") return undefined;

    const observer = new ResizeObserver(() => {
      redrawOverlay();
    });
    observer.observe(container);
    return () => observer.disconnect();
  }, [redrawOverlay]);

  useEffect(() => {
    if (status === "idle" || status === "error") {
      latestResultRef.current = null;
      redrawOverlay();
    } else if (status === "paused") {
      redrawOverlay();
    }
  }, [status, redrawOverlay]);

  const handleStart = async () => {
    setDetectionResult(null);
    setDetectionError(null);
    try {
      const session = await startSession({
        cameraSource: activeCameraLabel || "Front Camera",
        modelName: settings.model,
        resolution: settings.resolution,
        confidenceThreshold: settings.confidenceThreshold,
      });
      sessionIdRef.current = session.session_id;
      setActiveSessionId(session.session_id);
    } catch {
      await resetTracker().catch(() => {});
    }
    await startCamera();
  };

  const handlePause = () => {
    abortRef.current?.abort();
    inFlightRef.current = false;
    latestResultRef.current = null;
    setDetectionResult(null);
    pauseCamera();
  };

  const handleStop = async () => {
    abortRef.current?.abort();
    inFlightRef.current = false;
    latestResultRef.current = null;
    setDetectionResult(null);
    setDetectionError(null);
    renderDetectionOverlay(overlayCanvasRef.current, [], 0, 0);
    stopCamera();

    const sid = sessionIdRef.current;
    sessionIdRef.current = null;
    setActiveSessionId(null);
    if (sid !== null) {
      await endSession(sid).catch(() => {});
    } else {
      await resetTracker().catch(() => {});
    }
  };

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      if (sessionIdRef.current !== null) {
        endSession(sessionIdRef.current, { keepalive: true }).catch(() => {});
        sessionIdRef.current = null;
      }
    };
  }, []);

  const isStreaming = status === "running" || status === "paused";
  const combinedError = cameraError || detectionError;
  const liveCategoryEntries = Object.entries(
    detectionResult?.category_counts || {}
  ).sort((a, b) => b[1] - a[1]);
  const totalObjects = detectionResult?.total_count ?? 0;

  return (
    <div className="space-y-6">
      {/* Control Toolbar */}
      <SectionCard>
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-3">
            <select
              id="camera-select"
              aria-label="Camera source"
              value={selectedDeviceId}
              onChange={(e) => switchCamera(e.target.value)}
              disabled={status === "starting"}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-cyan-500 disabled:opacity-60 max-w-xs"
            >
              <option value={FACING_USER}>Front Camera (Default)</option>
              {devices
                .filter(
                  (cam) =>
                    !(cam.label || "").toLowerCase().includes("integrated camera")
                )
                .map((cam, idx) => (
                  <option key={cam.deviceId || idx} value={cam.deviceId}>
                    {cam.label || `External / Webcam ${idx + 1}`}
                  </option>
                ))}
            </select>

            <span className="text-[11px] font-mono px-2.5 py-1 rounded-md bg-slate-900 border border-slate-800 text-slate-400">
              {dimensions.width > 0
                ? `${dimensions.width}×${dimensions.height}`
                : settings.resolution}{" "}
              • Cam {captureFps} FPS
              {detectionResult
                ? ` • Infer ${detectionResult.inference_fps} FPS (${detectionResult.processing_time_ms} ms / E2E ${detectionResult.e2e_latency_ms} ms)`
                : ""}
            </span>

            {detectionResult?.frame_quality?.low_light_enhanced && (
              <span className="text-[11px] font-mono px-2 py-1 rounded-md bg-amber-500/10 border border-amber-500/30 text-amber-300">
                Low-Light Enhanced
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            {(status === "idle" || status === "error") && (
              <button
                type="button"
                onClick={handleStart}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold bg-cyan-600 hover:bg-cyan-500 text-white transition-colors cursor-pointer"
              >
                <Play className="h-3.5 w-3.5" />
                Start Camera
              </button>
            )}

            {status === "starting" && (
              <button
                type="button"
                disabled
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold bg-cyan-700 text-white opacity-70 cursor-not-allowed"
              >
                Starting...
              </button>
            )}

            {status === "running" && (
              <button
                type="button"
                onClick={handlePause}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold bg-amber-600 hover:bg-amber-500 text-white transition-colors cursor-pointer"
              >
                <Pause className="h-3.5 w-3.5" />
                Pause
              </button>
            )}

            {status === "paused" && (
              <button
                type="button"
                onClick={resumeCamera}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold bg-emerald-600 hover:bg-emerald-500 text-white transition-colors cursor-pointer"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Resume
              </button>
            )}

            <button
              type="button"
              onClick={handleStop}
              disabled={!isStreaming && status !== "starting"}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold bg-rose-600/90 hover:bg-rose-500 disabled:opacity-40 disabled:cursor-not-allowed text-white transition-colors cursor-pointer"
            >
              <Square className="h-3.5 w-3.5" />
              Stop Camera
            </button>
          </div>
        </div>
      </SectionCard>

      {/* Error Banner */}
      {combinedError && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 p-4 flex items-start gap-3 text-xs text-rose-200">
          <AlertCircle className="h-4 w-4 text-rose-400 shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold text-rose-300">
              {cameraError ? "Camera Error" : "Detection Error"}
            </p>
            <p className="mt-0.5 text-rose-200/90">{combinedError}</p>
          </div>
        </div>
      )}

      {/* Main Viewport + Live Object Counts */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <SectionCard
          title="Live Camera Preview"
          subtitle={
            isStreaming
              ? `${activeCameraLabel} • ${settings.model}`
              : "Browser MediaDevices stream with real-time YOLO overlay"
          }
          action={
            <div className="flex items-center gap-2">
              {activeSessionId !== null && (
                <span className="text-[11px] font-mono px-2.5 py-1 rounded-full bg-slate-900 border border-slate-800 text-slate-300">
                  Session #{activeSessionId}
                </span>
              )}
              <span className="text-[11px] font-mono px-2.5 py-1 rounded-full bg-slate-900 border border-slate-800 text-cyan-300">
                Total: {totalObjects}
              </span>
              <span
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-mono uppercase border ${
                  status === "running"
                    ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/30"
                    : status === "paused"
                      ? "bg-amber-500/10 text-amber-300 border-amber-500/30"
                      : status === "error"
                        ? "bg-rose-500/10 text-rose-300 border-rose-500/30"
                        : "bg-slate-900 text-slate-400 border-slate-800"
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    status === "running"
                      ? "bg-emerald-400 animate-pulse"
                      : status === "paused"
                        ? "bg-amber-400"
                        : status === "error"
                          ? "bg-rose-400"
                          : "bg-slate-500"
                  }`}
                />
                {status === "running"
                  ? "Live"
                  : status === "paused"
                    ? "Paused"
                    : status === "starting"
                      ? "Connecting"
                      : status === "error"
                        ? "Error"
                        : "Standby"}
              </span>
            </div>
          }
          className="xl:col-span-2"
        >
          <div
            ref={viewportContainerRef}
            className="relative aspect-video w-full rounded-xl overflow-hidden border border-slate-800 bg-[#050811] hud-grid flex items-center justify-center"
          >
            <video
              ref={videoRef}
              playsInline
              muted
              autoPlay
              className={`h-full w-full object-contain ${
                isStreaming ? "block" : "hidden"
              }`}
            />

            <canvas
              ref={overlayCanvasRef}
              className="pointer-events-none absolute inset-0 h-full w-full"
            />

            <div className="pointer-events-none absolute top-3 left-3 h-5 w-5 border-t-2 border-l-2 border-cyan-500/50" />
            <div className="pointer-events-none absolute top-3 right-3 h-5 w-5 border-t-2 border-r-2 border-cyan-500/50" />
            <div className="pointer-events-none absolute bottom-3 left-3 h-5 w-5 border-b-2 border-l-2 border-cyan-500/50" />
            <div className="pointer-events-none absolute bottom-3 right-3 h-5 w-5 border-b-2 border-r-2 border-cyan-500/50" />

            {!isStreaming && (
              <div className="relative z-10 text-center px-6 max-w-md">
                <div className="mx-auto mb-3 h-12 w-12 rounded-full bg-slate-900/90 border border-slate-800 flex items-center justify-center text-slate-400">
                  <VideoOff className="h-5 w-5" />
                </div>
                <p className="text-sm font-semibold text-slate-200">
                  {status === "starting"
                    ? "Requesting Camera Access..."
                    : "Webcam Standby"}
                </p>
                <p className="mt-1.5 text-xs text-slate-400">
                  Select Front, Rear, or External Camera and click{" "}
                  <span className="text-cyan-400 font-medium">Start Camera</span>{" "}
                  to begin real-time object detection.
                </p>
              </div>
            )}
          </div>
        </SectionCard>

        <SectionCard
          title="Live Detection"
          subtitle={
            detectionResult
              ? `${detectionResult.inference_fps} FPS • ${detectionResult.processing_time_ms} ms`
              : "Current-frame object counts"
          }
        >
          {liveCategoryEntries.length === 0 ? (
            <EmptyState
              icon={ScanLine}
              badge={isStreaming ? "Detection Active" : "Standby"}
              title={
                isStreaming
                  ? "No Objects in Camera View"
                  : "No Objects Detected"
              }
              description={
                isStreaming
                  ? "Live category counts will update here automatically as objects appear in the camera."
                  : "Start the camera to detect and count objects in real time."
              }
            />
          ) : (
            <div className="space-y-4">
              <div className="space-y-2 max-h-96 overflow-y-auto pr-1">
                {liveCategoryEntries.map(([name, count]) => {
                  const color = getCategoryColor(undefined, name);
                  return (
                    <div
                      key={name}
                      className="rounded-lg border border-slate-800 bg-slate-950/70 px-3.5 py-2.5 flex items-center justify-between"
                    >
                      <div className="flex items-center gap-2.5 min-w-0">
                        <span
                          className="h-2.5 w-2.5 rounded-full shrink-0"
                          style={{ backgroundColor: color }}
                        />
                        <span className="text-sm font-medium text-slate-100 capitalize truncate">
                          {name}
                        </span>
                      </div>
                      <span className="text-base font-mono font-bold text-white px-2.5 py-0.5 rounded bg-slate-900 border border-slate-700">
                        {count}
                      </span>
                    </div>
                  );
                })}
              </div>

              <div className="rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-4 py-3 flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-cyan-200">
                  Total Objects
                </span>
                <span className="text-xl font-mono font-bold text-cyan-300">
                  {totalObjects}
                </span>
              </div>
            </div>
          )}
        </SectionCard>
      </div>
    </div>
  );
}
