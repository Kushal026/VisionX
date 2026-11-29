import { Camera } from "lucide-react";

export default function DashboardPage({ onNavigate }) {
  return (
    <div className="space-y-8">
      {/* Hero Header */}
      <div className="space-y-2">
        <h2 className="text-4xl sm:text-5xl font-extrabold tracking-tight bg-gradient-to-r from-sky-400 via-cyan-400 to-teal-300 bg-clip-text text-transparent">
          VisionX
        </h2>
        <p className="text-sm sm:text-base text-slate-400">
          AI Powered Live Object Detection &amp; Counting System
        </p>
      </div>

      {/* Featured Live Detection Card */}
      <div className="relative overflow-hidden rounded-2xl border border-slate-800/90 bg-gradient-to-br from-[#0d1628] via-[#0a1220] to-[#081523] p-7 sm:p-8 shadow-xl max-w-xl">
        <div className="pointer-events-none absolute -top-20 -right-20 h-56 w-56 rounded-full bg-cyan-500/10 blur-3xl" />

        <div className="relative z-10 space-y-5">
          <div className="h-12 w-12 rounded-xl bg-gradient-to-br from-sky-400 to-cyan-400 flex items-center justify-center text-slate-950 shadow-[0_0_20px_rgba(34,211,238,0.25)]">
            <Camera className="h-6 w-6" />
          </div>

          <div className="space-y-2">
            <h3 className="text-xl font-bold text-white">
              Live Object Detection
            </h3>
            <p className="text-sm text-slate-400 leading-relaxed">
              Stream your webcam, detect multiple objects simultaneously, and
              view real-time category counts frame by frame with live FPS.
            </p>
          </div>

          <button
            type="button"
            onClick={() => onNavigate("live")}
            className="inline-flex items-center justify-center px-6 py-2.5 rounded-full text-sm font-semibold text-slate-950 bg-gradient-to-r from-sky-400 to-cyan-300 hover:from-sky-300 hover:to-cyan-200 transition-all shadow-[0_0_20px_rgba(34,211,238,0.25)] cursor-pointer"
          >
            Start Camera
          </button>
        </div>
      </div>
    </div>
  );
}
