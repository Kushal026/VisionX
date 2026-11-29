import {
  Home,
  Video,
  BarChart3,
  History,
  Settings,
  Cpu,
} from "lucide-react";

const NAV_ITEMS = [
  { id: "dashboard", label: "Home", icon: Home },
  { id: "live", label: "Live Detection", icon: Video },
  { id: "analytics", label: "Analytics", icon: BarChart3 },
  { id: "history", label: "History", icon: History },
  { id: "settings", label: "Settings", icon: Settings },
];

export default function Sidebar({ activePage, onNavigate }) {
  return (
    <aside className="w-64 flex flex-col border-r border-slate-800/80 bg-[#080d1a] shrink-0">
      {/* Brand */}
      <div className="h-16 px-4 flex items-center border-b border-slate-800/80">
        <div className="flex items-center gap-3 overflow-hidden">
          <div className="h-9 w-9 shrink-0 rounded-lg bg-cyan-500/15 border border-cyan-400/30 flex items-center justify-center text-cyan-400 shadow-[0_0_16px_rgba(34,211,238,0.15)]">
            <Cpu className="h-5 w-5" />
          </div>
          <span className="font-semibold text-base tracking-tight text-white truncate">
            VisionX
          </span>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 p-3 space-y-1.5">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activePage === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onNavigate(item.id)}
              className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all cursor-pointer ${
                isActive
                  ? "bg-cyan-500/12 text-cyan-300 border border-cyan-500/30 shadow-[0_0_15px_rgba(34,211,238,0.08)]"
                  : "text-slate-400 hover:text-slate-100 hover:bg-slate-800/50 border border-transparent"
              }`}
            >
              <Icon
                className={`h-4 w-4 shrink-0 ${
                  isActive ? "text-cyan-400" : "text-slate-400"
                }`}
              />
              <span className="truncate">{item.label}</span>
            </button>
          );
        })}
      </nav>
    </aside>
  );
}
