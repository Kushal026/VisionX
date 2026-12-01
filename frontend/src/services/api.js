const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000/api";

/**
 * Build WebSocket URL for continuous live frame detection.
 */
export function getDetectWebSocketUrl() {
  const wsBase = API_BASE_URL.replace(/^http/i, "ws");
  return `${wsBase}/ws/detect`;
}

/**
 * Fetch backend service health status.
 * @returns {Promise<object>} Health check payload from the FastAPI backend.
 */
export async function fetchHealthStatus() {
  const response = await fetch(`${API_BASE_URL}/health`, {
    method: "GET",
    headers: {
      Accept: "application/json",
    },
  });

  if (!response.ok) {
    throw new Error(`Health check failed with status ${response.status}`);
  }

  return response.json();
}

/**
 * Send a captured video frame (Blob) to the FastAPI YOLO detection endpoint.
 */
export async function detectFrame(
  imageBlob,
  { confidence = 0.25, iou = 0.5, imgsz = 640 } = {},
  signal
) {
  const formData = new FormData();
  formData.append("file", imageBlob, "frame.jpg");
  formData.append("confidence", String(confidence));
  formData.append("iou", String(iou));
  formData.append("imgsz", String(imgsz));

  const response = await fetch(`${API_BASE_URL}/detect`, {
    method: "POST",
    body: formData,
    signal,
  });

  if (!response.ok) {
    let detail = `Detection request failed with status ${response.status}`;
    try {
      const errData = await response.json();
      if (errData?.detail) detail = errData.detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }

  return response.json();
}

/**
 * Send a captured video frame (Blob) to the FastAPI YOLO + ByteTrack tracking endpoint.
 */
export async function trackFrame(
  imageBlob,
  { confidence = 0.5, iou = 0.45, imgsz = 640 } = {},
  signal
) {
  const formData = new FormData();
  formData.append("file", imageBlob, "frame.jpg");
  formData.append("confidence", String(confidence));
  formData.append("iou", String(iou));
  formData.append("imgsz", String(imgsz));

  const response = await fetch(`${API_BASE_URL}/track`, {
    method: "POST",
    body: formData,
    signal,
  });

  if (!response.ok) {
    let detail = `Tracking request failed with status ${response.status}`;
    try {
      const errData = await response.json();
      if (errData?.detail) detail = errData.detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }

  return response.json();
}

/**
 * Reset active ByteTrack tracking IDs and cumulative counts on the backend.
 */
export async function resetTracker() {
  const response = await fetch(`${API_BASE_URL}/track/reset`, {
    method: "POST",
  });
  if (!response.ok) {
    throw new Error(`Tracker reset failed with status ${response.status}`);
  }
  return response.json();
}

/**
 * Start a persisted detection session in SQLite.
 */
export async function startSession({
  cameraSource = "Default Camera",
  modelName = "yoloe-11s-seg.pt",
  resolution = "1280x720",
  confidenceThreshold = 0.25,
} = {}) {
  const response = await fetch(`${API_BASE_URL}/sessions/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      camera_source: cameraSource,
      model_name: modelName,
      resolution,
      confidence_threshold: confidenceThreshold,
    }),
  });
  if (!response.ok) {
    throw new Error(`Failed to start session (${response.status})`);
  }
  return response.json();
}

/**
 * Finalize a detection session and persist summary & category counts.
 */
export async function endSession(sessionId, { keepalive = false } = {}) {
  const response = await fetch(`${API_BASE_URL}/sessions/${sessionId}/end`, {
    method: "POST",
    keepalive,
  });
  if (!response.ok) {
    throw new Error(`Failed to end session (${response.status})`);
  }
  return response.json();
}

/**
 * Fetch detection session history with optional YYYY-MM-DD date filters.
 */
export async function fetchSessions({ startDate = "", endDate = "", limit = 100 } = {}) {
  const params = new URLSearchParams();
  if (startDate) params.set("start_date", startDate);
  if (endDate) params.set("end_date", endDate);
  if (limit) params.set("limit", String(limit));

  const query = params.toString();
  const response = await fetch(
    `${API_BASE_URL}/sessions${query ? `?${query}` : ""}`
  );
  if (!response.ok) {
    throw new Error(`Failed to fetch sessions (${response.status})`);
  }
  return response.json();
}

/**
 * Fetch aggregated analytics overview from SQLite.
 */
export async function fetchAnalytics() {
  const response = await fetch(`${API_BASE_URL}/analytics`);
  if (!response.ok) {
    throw new Error(`Failed to fetch analytics (${response.status})`);
  }
  return response.json();
}

/**
 * Build CSV export URL with optional date filters.
 */
export function getExportCsvUrl({ startDate = "", endDate = "" } = {}) {
  const params = new URLSearchParams();
  if (startDate) params.set("start_date", startDate);
  if (endDate) params.set("end_date", endDate);
  const query = params.toString();
  return `${API_BASE_URL}/sessions/export${query ? `?${query}` : ""}`;
}

/**
 * Fetch active backend model, device, and open-vocabulary prompt configuration.
 */
export async function fetchBackendConfig() {
  const response = await fetch(`${API_BASE_URL}/config`);
  if (!response.ok) {
    throw new Error(`Failed to fetch config (${response.status})`);
  }
  return response.json();
}

/**
 * Sync inference configuration (model variant, prompts, confidence, NMS IoU, imgsz) with backend.
 */
export async function updateBackendConfig({
  model,
  confidenceThreshold,
  iouThreshold,
  imgsz,
  prompts,
}) {
  const body = {
    model,
    confidence_threshold: confidenceThreshold,
    iou_threshold: iouThreshold,
    imgsz,
  };
  if (prompts !== undefined) {
    body.prompts = prompts;
  }

  const response = await fetch(`${API_BASE_URL}/config`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    let detail = `Failed to update backend configuration (${response.status})`;
    try {
      const errData = await response.json();
      if (errData?.detail) detail = errData.detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return response.json();
}
