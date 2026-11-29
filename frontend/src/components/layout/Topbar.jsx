const PAGE_TITLES = {
  dashboard: {
    title: "System Dashboard",
    subtitle: "Real-time telemetry, camera status, and object detection overview",
  },
  live: {
    title: "Live Detection",
    subtitle: "Camera stream preview, inference overlay, and session controls",
  },
  analytics: {
    title: "Detection Analytics",
    subtitle: "Category distribution, confidence metrics, and detection statistics",
  },
  history: {
    title: "Session History",
    subtitle: "Archived detection sessions, timestamps, and summaries",
  },
  settings: {
    title: "System Settings",
    subtitle: "Model selection, confidence thresholds, and input resolution",
  },
};

export default function Topbar({ activePage }) {
  const meta = PAGE_TITLES[activePage] || PAGE_TITLES.dashboard;

  return (
    <header className="h-16 px-6 border-b border-slate-800/80 bg-[#080d1a]/90 backdrop-blur flex items-center justify-between gap-4 shrink-0">
      <div className="min-w-0">
        <h1 className="text-base sm:text-lg font-semibold text-white truncate">
          {meta.title}
        </h1>
      </div>
    </header>
  );
}
