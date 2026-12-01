import { useEffect, useState } from "react";
import { Sliders, Check, AlertCircle } from "lucide-react";
import SectionCard from "../components/ui/SectionCard";
import { fetchBackendConfig, updateBackendConfig } from "../services/api";

const MODELS = [
  {
    id: "yoloe-11s-seg.pt",
    label: "YOLOE-11s (Open-Vocabulary Everyday Objects — Recommended)",
    openVocab: true,
  },
  {
    id: "yolov8s-worldv2.pt",
    label: "YOLO-World v2s (Open-Vocabulary Text Prompts)",
    openVocab: true,
  },
  {
    id: "yolo26s.pt",
    label: "YOLO26s (Fastest Conventional 80-Class)",
    openVocab: false,
  },
  {
    id: "yolo11s.pt",
    label: "YOLO11s (Balanced Conventional 80-Class)",
    openVocab: false,
  },
  {
    id: "yolo11m.pt",
    label: "YOLO11m (High-Accuracy Conventional 80-Class)",
    openVocab: false,
  },
  {
    id: "weights/visionx_custom_best.pt",
    label: "VisionX 612-Class Custom Model (visionx_custom_best.pt)",
    openVocab: false,
  },
];

const RESOLUTIONS = ["640x480", "1280x720", "1920x1080"];
const INFERENCE_SIZES = [320, 480, 640, 768, 960];
const FRAME_INTERVALS = [
  { value: 50, label: "50 ms (Adaptive Max)" },
  { value: 60, label: "60 ms (~16.7 FPS max)" },
  { value: 80, label: "80 ms (~12.5 FPS max)" },
  { value: 100, label: "100 ms (~10 FPS max)" },
  { value: 150, label: "150 ms (~6.7 FPS max)" },
  { value: 250, label: "250 ms (~4 FPS max)" },
  { value: 500, label: "500 ms (~2 FPS max)" },
];

export default function SettingsPage({ settings, onUpdateSettings }) {
  const [draft, setDraft] = useState(settings);
  const [promptsText, setPromptsText] = useState("");
  const [deviceInfo, setDeviceInfo] = useState(null);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    let active = true;
    fetchBackendConfig()
      .then((cfg) => {
        if (!active) return;
        if (Array.isArray(cfg.prompts)) {
          setPromptsText(cfg.prompts.join(", "));
        }
        setDeviceInfo(
          `${(cfg.device || "cpu").toUpperCase()}${cfg.fp16 ? " (FP16)" : " (FP32)"}`
        );
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  const selectedModelMeta = MODELS.find((m) => m.id === draft.model);
  const isOpenVocab = Boolean(selectedModelMeta?.openVocab);

  const handleSave = async (e) => {
    e.preventDefault();
    setSaving(true);
    setError(null);
    setSaved(false);

    const parsedPrompts = promptsText
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);

    try {
      const updated = await updateBackendConfig({
        model: draft.model,
        confidenceThreshold: draft.confidenceThreshold,
        iouThreshold: draft.iouThreshold,
        imgsz: draft.imgsz,
        prompts: isOpenVocab && parsedPrompts.length > 0 ? parsedPrompts : undefined,
      });
      setDeviceInfo(
        `${(updated.device || "cpu").toUpperCase()}${updated.fp16 ? " (FP16)" : " (FP32)"}`
      );
      onUpdateSettings(draft);
      setSaved(true);
      setTimeout(() => setSaved(false), 2500);
    } catch (err) {
      onUpdateSettings(draft);
      setError(
        err.message ||
          "Saved locally, but could not sync with FastAPI backend."
      );
    } finally {
      setSaving(false);
    }
  };

  return (
    <form onSubmit={handleSave} className="space-y-6 max-w-3xl">
      <SectionCard
        title="Model & Inference Optimization"
        subtitle={
          deviceInfo
            ? `Active Execution Device: ${deviceInfo}`
            : "Changes are applied directly to the FastAPI detection engine"
        }
        action={<Sliders className="h-4 w-4 text-cyan-400" />}
      >
        <div className="space-y-6">
          {/* Confidence Threshold */}
          <div>
            <div className="flex items-center justify-between mb-2">
              <label
                htmlFor="confidence-range"
                className="text-xs font-medium text-slate-200"
              >
                Confidence Threshold
              </label>
              <span className="text-xs font-mono px-2 py-0.5 rounded bg-cyan-500/15 text-cyan-300 border border-cyan-500/30">
                {draft.confidenceThreshold.toFixed(2)}
              </span>
            </div>
            <input
              id="confidence-range"
              type="range"
              min="0.1"
              max="0.95"
              step="0.05"
              value={draft.confidenceThreshold}
              onChange={(e) =>
                setDraft({
                  ...draft,
                  confidenceThreshold: parseFloat(e.target.value),
                })
              }
              className="w-full accent-cyan-400 cursor-pointer"
            />
            <p className="mt-1 text-[11px] text-slate-400">
              Minimum probability score required for a detection to be kept.
            </p>
          </div>

          {/* NMS IoU Threshold */}
          <div>
            <div className="flex items-center justify-between mb-2">
              <label
                htmlFor="iou-range"
                className="text-xs font-medium text-slate-200"
              >
                NMS IoU Threshold
              </label>
              <span className="text-xs font-mono px-2 py-0.5 rounded bg-violet-500/15 text-violet-300 border border-violet-500/30">
                {draft.iouThreshold.toFixed(2)}
              </span>
            </div>
            <input
              id="iou-range"
              type="range"
              min="0.2"
              max="0.85"
              step="0.05"
              value={draft.iouThreshold}
              onChange={(e) =>
                setDraft({
                  ...draft,
                  iouThreshold: parseFloat(e.target.value),
                })
              }
              className="w-full accent-violet-400 cursor-pointer"
            />
            <p className="mt-1 text-[11px] text-slate-400">
              Non-Maximum Suppression overlap threshold.
            </p>
          </div>

          {/* Grid for selects */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label
                htmlFor="model-select"
                className="block text-xs font-medium text-slate-200 mb-2"
              >
                Detection Model
              </label>
              <select
                id="model-select"
                value={draft.model}
                onChange={(e) => setDraft({ ...draft, model: e.target.value })}
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-cyan-500"
              >
                {MODELS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="imgsz-select"
                className="block text-xs font-medium text-slate-200 mb-2"
              >
                Inference Image Size (imgsz)
              </label>
              <select
                id="imgsz-select"
                value={draft.imgsz}
                onChange={(e) =>
                  setDraft({ ...draft, imgsz: parseInt(e.target.value, 10) })
                }
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-cyan-500"
              >
                {INFERENCE_SIZES.map((sz) => (
                  <option key={sz} value={sz}>
                    {sz}px {sz === 640 ? "(Recommended)" : ""}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="resolution-select"
                className="block text-xs font-medium text-slate-200 mb-2"
              >
                Webcam Capture Resolution
              </label>
              <select
                id="resolution-select"
                value={draft.resolution}
                onChange={(e) =>
                  setDraft({ ...draft, resolution: e.target.value })
                }
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-cyan-500"
              >
                {RESOLUTIONS.map((res) => (
                  <option key={res} value={res}>
                    {res}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="interval-select"
                className="block text-xs font-medium text-slate-200 mb-2"
              >
                Frame Skipping Interval
              </label>
              <select
                id="interval-select"
                value={draft.frameIntervalMs}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    frameIntervalMs: parseInt(e.target.value, 10),
                  })
                }
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-cyan-500"
              >
                {FRAME_INTERVALS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Open-Vocabulary Prompts */}
          {isOpenVocab && (
            <div>
              <label
                htmlFor="prompts-input"
                className="block text-xs font-medium text-slate-200 mb-2"
              >
                Open-Vocabulary Object Prompts (comma-separated)
              </label>
              <textarea
                id="prompts-input"
                rows={4}
                value={promptsText}
                onChange={(e) => setPromptsText(e.target.value)}
                placeholder="person, pen, pencil, ruler, eraser, marker, notebook, remote control, headphones, charger..."
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-200 font-mono focus:outline-none focus:border-cyan-500"
              />
              <p className="mt-1 text-[11px] text-slate-400">
                Edit or add everyday object names for YOLOE / YOLO-World
                text-prompted recognition.
              </p>
            </div>
          )}

          {error && (
            <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 flex items-center gap-2 text-xs text-amber-200">
              <AlertCircle className="h-4 w-4 text-amber-400 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <div className="pt-2 flex items-center gap-3">
            <button
              type="submit"
              disabled={saving}
              className="px-4 py-2 rounded-lg text-xs font-semibold bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white transition-colors cursor-pointer"
            >
              {saving ? "Applying Configuration..." : "Save & Apply Configuration"}
            </button>
            {saved && (
              <span className="inline-flex items-center gap-1 text-xs text-emerald-400">
                <Check className="h-3.5 w-3.5" />
                Applied to backend
              </span>
            )}
          </div>
        </div>
      </SectionCard>
    </form>
  );
}
