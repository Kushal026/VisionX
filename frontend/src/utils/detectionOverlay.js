const CATEGORY_PALETTE = [
  "#22d3ee", // cyan
  "#34d399", // emerald
  "#f59e0b", // amber
  "#a78bfa", // violet
  "#fb7185", // rose
  "#38bdf8", // sky
  "#4ade80", // green
  "#f472b6", // pink
  "#facc15", // yellow
  "#2dd4bf", // teal
];

/**
 * Return a consistent hex color for a given object class ID/name.
 */
export function getCategoryColor(classId, className = "") {
  if (typeof classId === "number" && Number.isFinite(classId)) {
    return CATEGORY_PALETTE[Math.abs(classId) % CATEGORY_PALETTE.length];
  }
  let hash = 0;
  for (let i = 0; i < className.length; i += 1) {
    hash = (hash * 31 + className.charCodeAt(i)) | 0;
  }
  return CATEGORY_PALETTE[Math.abs(hash) % CATEGORY_PALETTE.length];
}

/**
 * Compute the exact rendered rectangle of an object-contain video inside its container.
 */
export function computeRenderedVideoRect(
  containerWidth,
  containerHeight,
  videoWidth,
  videoHeight
) {
  if (
    !containerWidth ||
    !containerHeight ||
    !videoWidth ||
    !videoHeight
  ) {
    return {
      offsetX: 0,
      offsetY: 0,
      renderedWidth: containerWidth,
      renderedHeight: containerHeight,
      scaleX: 1,
      scaleY: 1,
    };
  }

  const containerAspect = containerWidth / containerHeight;
  const videoAspect = videoWidth / videoHeight;

  let renderedWidth;
  let renderedHeight;
  let offsetX = 0;
  let offsetY = 0;

  if (videoAspect > containerAspect) {
    renderedWidth = containerWidth;
    renderedHeight = containerWidth / videoAspect;
    offsetY = (containerHeight - renderedHeight) / 2;
  } else {
    renderedHeight = containerHeight;
    renderedWidth = containerHeight * videoAspect;
    offsetX = (containerWidth - renderedWidth) / 2;
  }

  return {
    offsetX,
    offsetY,
    renderedWidth,
    renderedHeight,
    scaleX: renderedWidth / videoWidth,
    scaleY: renderedHeight / videoHeight,
  };
}

/**
 * Apply lightweight EMA smoothing to bounding box coordinates per track_id
 * to reduce jitter without modifying class predictions or confidence scores.
 */
export function smoothDetectionsByTrackId(detections, prevBoxMap, alpha = 0.65) {
  if (!detections || detections.length === 0) {
    prevBoxMap.clear();
    return detections || [];
  }

  const activeIds = new Set();
  const smoothed = detections.map((item) => {
    if (item.track_id === null || item.track_id === undefined) {
      return item;
    }
    activeIds.add(item.track_id);
    const prev = prevBoxMap.get(item.track_id);
    if (!prev) {
      prevBoxMap.set(item.track_id, item.bbox);
      return item;
    }

    const nextBox = {
      x1: alpha * item.bbox.x1 + (1 - alpha) * prev.x1,
      y1: alpha * item.bbox.y1 + (1 - alpha) * prev.y1,
      x2: alpha * item.bbox.x2 + (1 - alpha) * prev.x2,
      y2: alpha * item.bbox.y2 + (1 - alpha) * prev.y2,
    };
    prevBoxMap.set(item.track_id, nextBox);
    return { ...item, bbox: nextBox };
  });

  for (const existingId of prevBoxMap.keys()) {
    if (!activeIds.has(existingId)) {
      prevBoxMap.delete(existingId);
    }
  }

  return smoothed;
}

/**
 * Render YOLO bounding boxes, category names, and confidence percentages
 * onto a transparent overlay canvas aligned to the displayed video.
 */
export function renderDetectionOverlay(
  canvas,
  detections,
  sourceWidth,
  sourceHeight
) {
  if (!canvas) return;

  const rect = canvas.getBoundingClientRect();
  const displayWidth = rect.width;
  const displayHeight = rect.height;
  if (displayWidth <= 0 || displayHeight <= 0) return;

  const dpr = window.devicePixelRatio || 1;
  const targetWidth = Math.round(displayWidth * dpr);
  const targetHeight = Math.round(displayHeight * dpr);

  if (canvas.width !== targetWidth || canvas.height !== targetHeight) {
    canvas.width = targetWidth;
    canvas.height = targetHeight;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, displayWidth, displayHeight);

  if (!detections || detections.length === 0) {
    ctx.restore();
    return;
  }

  const { offsetX, offsetY, scaleX, scaleY } = computeRenderedVideoRect(
    displayWidth,
    displayHeight,
    sourceWidth,
    sourceHeight
  );

  ctx.font = "600 12px Inter, system-ui, -apple-system, sans-serif";
  ctx.textBaseline = "middle";

  for (const item of detections) {
    const { x1, y1, x2, y2 } = item.bbox;
    const boxX = offsetX + x1 * scaleX;
    const boxY = offsetY + y1 * scaleY;
    const boxW = Math.max(2, (x2 - x1) * scaleX);
    const boxH = Math.max(2, (y2 - y1) * scaleY);

    const color = getCategoryColor(item.class_id, item.class_name);
    const label = item.class_name;

    // Subtle translucent fill
    ctx.fillStyle = `${color}18`;
    ctx.fillRect(boxX, boxY, boxW, boxH);

    // Bounding box stroke
    ctx.lineWidth = 2;
    ctx.strokeStyle = color;
    ctx.strokeRect(boxX, boxY, boxW, boxH);

    // Label pill positioned above box (clamped inside top edge)
    const textWidth = ctx.measureText(label).width;
    const padX = 7;
    const pillW = textWidth + padX * 2;
    const pillH = 22;
    const pillX = Math.max(0, Math.min(displayWidth - pillW, boxX));
    const pillY = boxY - pillH >= 0 ? boxY - pillH : boxY;

    ctx.fillStyle = "rgba(5, 8, 17, 0.88)";
    ctx.fillRect(pillX, pillY, pillW, pillH);

    ctx.lineWidth = 1.5;
    ctx.strokeStyle = color;
    ctx.strokeRect(pillX, pillY, pillW, pillH);

    ctx.fillStyle = color;
    ctx.fillText(label, pillX + padX, pillY + pillH / 2);
  }

  ctx.restore();
}
