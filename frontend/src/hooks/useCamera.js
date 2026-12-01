import { useCallback, useEffect, useRef, useState } from "react";

const RESOLUTION_MAP = {
  "640x480": { width: { ideal: 640 }, height: { ideal: 480 } },
  "1280x720": { width: { ideal: 1280 }, height: { ideal: 720 } },
  "1920x1080": { width: { ideal: 1920 }, height: { ideal: 1080 } },
};

export const FACING_USER = "facing:user";
export const FACING_ENVIRONMENT = "facing:environment";

function mapCameraError(err) {
  if (!err) return "An unknown camera error occurred.";
  switch (err.name) {
    case "NotAllowedError":
    case "PermissionDeniedError":
      return "Camera permission was denied. Please allow camera access in your browser site settings and try again.";
    case "NotFoundError":
    case "DevicesNotFoundError":
      return "No camera device was found for the selected camera mode. Please connect a webcam or switch camera.";
    case "NotReadableError":
    case "TrackStartError":
      return "Camera is currently in use by another application or could not be read.";
    case "OverconstrainedError":
    case "ConstraintNotSatisfiedError":
      return "The selected camera does not support the requested mode or resolution.";
    case "SecurityError":
      return "Camera access requires a secure context (HTTPS or localhost).";
    default:
      return err.message || "Failed to access camera.";
  }
}

/**
 * Reusable EmoSense-style hook for browser-based webcam access,
 * front/rear/external camera switching, Canvas frame capture, and cleanup.
 */
export function useCamera({
  resolution = "1280x720",
  onFrame,
  shouldCapture,
} = {}) {
  const videoRef = useRef(null);
  const captureCanvasRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const streamRef = useRef(null);
  const rafIdRef = useRef(null);
  const onFrameRef = useRef(onFrame);
  const shouldCaptureRef = useRef(shouldCapture);
  const lastCaptureFpsRef = useRef(0);

  const [status, setStatus] = useState("idle"); // idle | starting | running | paused | error
  const [error, setError] = useState(null);
  const [devices, setDevices] = useState([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState(FACING_USER);
  const [activeCameraLabel, setActiveCameraLabel] = useState("Front Camera");
  const [dimensions, setDimensions] = useState({ width: 0, height: 0 });
  const [captureFps, setCaptureFps] = useState(0);

  onFrameRef.current = onFrame;
  shouldCaptureRef.current = shouldCapture;

  const stopFrameLoop = useCallback(() => {
    if (rafIdRef.current !== null) {
      cancelAnimationFrame(rafIdRef.current);
      rafIdRef.current = null;
    }
  }, []);

  const stopTracks = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return [];
    try {
      const allDevices = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = allDevices.filter((d) => d.kind === "videoinput");
      setDevices(videoInputs);
      return videoInputs;
    } catch {
      return [];
    }
  }, []);

  const startFrameLoop = useCallback(() => {
    stopFrameLoop();
    let frameCount = 0;
    let lastFpsTime = performance.now();

    const tick = (now) => {
      const video = videoRef.current;
      if (!video || video.paused || video.ended) {
        return;
      }

      if (
        video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
        (!shouldCaptureRef.current || shouldCaptureRef.current())
      ) {
        const vw = video.videoWidth;
        const vh = video.videoHeight;

        if (vw > 0 && vh > 0) {
          if (!captureCanvasRef.current) {
            captureCanvasRef.current = document.createElement("canvas");
          }
          const captureCanvas = captureCanvasRef.current;
          if (captureCanvas.width !== vw || captureCanvas.height !== vh) {
            captureCanvas.width = vw;
            captureCanvas.height = vh;
          }

          const ctx = captureCanvas.getContext("2d", {
            willReadFrequently: true,
          });
          if (ctx) {
            ctx.drawImage(video, 0, 0, vw, vh);
            if (onFrameRef.current) {
              onFrameRef.current(captureCanvas, { width: vw, height: vh });
            }
          }
        }
      }

      frameCount += 1;
      if (now - lastFpsTime >= 1000) {
        const nextFps = Math.round((frameCount * 1000) / (now - lastFpsTime));
        if (nextFps !== lastCaptureFpsRef.current) {
          lastCaptureFpsRef.current = nextFps;
          setCaptureFps(nextFps);
        }
        frameCount = 0;
        lastFpsTime = now;
      }

      rafIdRef.current = requestAnimationFrame(tick);
    };

    rafIdRef.current = requestAnimationFrame(tick);
  }, [stopFrameLoop]);

  const startCamera = useCallback(
    async (overrideSelection) => {
      if (!navigator.mediaDevices?.getUserMedia) {
        setStatus("error");
        setError(
          "Camera API (navigator.mediaDevices.getUserMedia) is not supported in this browser or context."
        );
        return;
      }

      // Release old media tracks before starting/switching
      stopFrameLoop();
      stopTracks();
      setStatus("starting");
      setError(null);

      const target =
        overrideSelection !== undefined ? overrideSelection : selectedDeviceId;
      const resConstraint =
        RESOLUTION_MAP[resolution] || RESOLUTION_MAP["1280x720"];

      let videoConstraints;
      if (target === FACING_ENVIRONMENT) {
        videoConstraints = {
          ...resConstraint,
          facingMode: { ideal: "environment" },
        };
      } else if (!target || target === FACING_USER) {
        videoConstraints = {
          ...resConstraint,
          facingMode: { ideal: "user" },
        };
      } else {
        videoConstraints = {
          ...resConstraint,
          deviceId: { exact: target },
        };
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraints,
          audio: false,
        });

        streamRef.current = stream;

        const activeTrack = stream.getVideoTracks()[0];
        if (activeTrack?.label) {
          setActiveCameraLabel(activeTrack.label);
        } else if (target === FACING_ENVIRONMENT) {
          setActiveCameraLabel("Rear Camera");
        } else {
          setActiveCameraLabel("Front Camera");
        }

        const video = videoRef.current;
        if (video) {
          video.srcObject = stream;
          await new Promise((resolve) => {
            if (video.readyState >= 1) {
              resolve();
            } else {
              video.onloadedmetadata = () => resolve();
            }
          });
          await video.play();
          setDimensions({
            width: video.videoWidth,
            height: video.videoHeight,
          });
        }

        await refreshDevices();
        setStatus("running");
        startFrameLoop();
      } catch (err) {
        stopTracks();
        setStatus("error");
        setError(mapCameraError(err));
      }
    },
    [
      refreshDevices,
      resolution,
      selectedDeviceId,
      startFrameLoop,
      stopFrameLoop,
      stopTracks,
    ]
  );

  const pauseCamera = useCallback(() => {
    if (status !== "running") return;
    stopFrameLoop();
    if (videoRef.current && !videoRef.current.paused) {
      videoRef.current.pause();
    }
    setCaptureFps(0);
    setStatus("paused");
  }, [status, stopFrameLoop]);

  const resumeCamera = useCallback(async () => {
    if (status !== "paused" || !videoRef.current) return;
    try {
      await videoRef.current.play();
      setStatus("running");
      startFrameLoop();
    } catch (err) {
      setStatus("error");
      setError(mapCameraError(err));
    }
  }, [startFrameLoop, status]);

  const stopCamera = useCallback(() => {
    stopFrameLoop();
    stopTracks();
    const overlay = overlayCanvasRef.current;
    if (overlay) {
      const ctx = overlay.getContext("2d");
      ctx?.clearRect(0, 0, overlay.width, overlay.height);
    }
    setDimensions({ width: 0, height: 0 });
    setCaptureFps(0);
    setError(null);
    setStatus("idle");
  }, [stopFrameLoop, stopTracks]);

  const switchCamera = useCallback(
    async (newSelection) => {
      setSelectedDeviceId(newSelection);
      if (status === "running" || status === "paused") {
        await startCamera(newSelection);
      }
    },
    [startCamera, status]
  );

  useEffect(() => {
    refreshDevices();
    const mediaDevices = navigator.mediaDevices;
    if (mediaDevices?.addEventListener) {
      mediaDevices.addEventListener("devicechange", refreshDevices);
      return () => {
        mediaDevices.removeEventListener("devicechange", refreshDevices);
      };
    }
    return undefined;
  }, [refreshDevices]);

  useEffect(() => {
    return () => {
      stopFrameLoop();
      stopTracks();
    };
  }, [stopFrameLoop, stopTracks]);

  return {
    videoRef,
    overlayCanvasRef,
    captureCanvasRef,
    status,
    error,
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
  };
}
