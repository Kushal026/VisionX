export default function EmptyState({
  icon: Icon,
  title,
  description,
  badge = "Awaiting Backend Integration",
}) {
  return (
    <div className="flex flex-col items-center justify-center text-center py-10 px-6 rounded-lg border border-dashed border-slate-800 bg-slate-950/40">
      {Icon && (
        <div className="h-11 w-11 rounded-full bg-slate-900 border border-slate-800 flex items-center justify-center text-slate-400 mb-3">
          <Icon className="h-5 w-5" />
        </div>
      )}
      {badge && (
        <span className="mb-2 inline-flex items-center px-2.5 py-0.5 rounded-full text-[11px] font-mono uppercase tracking-wider bg-slate-800/80 text-cyan-300/90 border border-slate-700">
          {badge}
        </span>
      )}
      <h3 className="text-sm font-semibold text-slate-200">{title}</h3>
      <p className="mt-1 text-xs text-slate-400 max-w-md">{description}</p>
    </div>
  );
}
