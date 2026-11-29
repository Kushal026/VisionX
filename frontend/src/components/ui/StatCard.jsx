export default function StatCard({
  label,
  value,
  subtext,
  icon: Icon,
  accent = "cyan",
}) {
  const accents = {
    cyan: "text-cyan-400 bg-cyan-500/10 border-cyan-500/25",
    emerald: "text-emerald-400 bg-emerald-500/10 border-emerald-500/25",
    amber: "text-amber-400 bg-amber-500/10 border-amber-500/25",
    violet: "text-violet-400 bg-violet-500/10 border-violet-500/25",
    slate: "text-slate-400 bg-slate-800/60 border-slate-700/60",
  };

  return (
    <div className="rounded-xl border border-slate-800/90 bg-[#0b1222]/90 p-5 flex items-start justify-between gap-4 hover:border-slate-700/90 transition-colors">
      <div className="min-w-0">
        <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
          {label}
        </p>
        <p className="mt-2 text-2xl font-semibold tracking-tight text-white font-mono">
          {value}
        </p>
        {subtext && (
          <p className="mt-1.5 text-xs text-slate-400 truncate">{subtext}</p>
        )}
      </div>

      {Icon && (
        <div
          className={`h-10 w-10 rounded-lg border flex items-center justify-center shrink-0 ${
            accents[accent] || accents.cyan
          }`}
        >
          <Icon className="h-5 w-5" />
        </div>
      )}
    </div>
  );
}
