import { useCallback, useEffect, useState } from "react";
import { History, Download, Filter, X } from "lucide-react";
import SectionCard from "../components/ui/SectionCard";
import EmptyState from "../components/ui/EmptyState";
import { fetchSessions, getExportCsvUrl } from "../services/api";

export default function HistoryPage() {
  const [sessions, setSessions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");

  const loadHistory = useCallback(async (from = "", to = "") => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchSessions({ startDate: from, endDate: to });
      setSessions(data.sessions || []);
    } catch (err) {
      setError(err.message || "Failed to load session history");
      setSessions([]);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  const handleFilterSubmit = (e) => {
    e.preventDefault();
    loadHistory(startDate, endDate);
  };

  const handleClearFilters = () => {
    setStartDate("");
    setEndDate("");
    loadHistory("", "");
  };

  const exportUrl = getExportCsvUrl({ startDate, endDate });

  return (
    <div className="space-y-6">
      <SectionCard
        title="Previous Detection Sessions"
        subtitle="Chronological log of recorded camera & YOLO inference sessions"
        action={
          <a
            href={exportUrl}
            download="visionx-detection-report.csv"
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold bg-cyan-600 hover:bg-cyan-500 text-white transition-colors"
          >
            <Download className="h-3.5 w-3.5" />
            Export CSV
          </a>
        }
      >
        {/* Date Filter Bar */}
        <form
          onSubmit={handleFilterSubmit}
          className="flex flex-wrap items-end gap-3 mb-5 pb-4 border-b border-slate-800/80"
        >
          <div>
            <label
              htmlFor="start-date"
              className="block text-[11px] uppercase tracking-wider text-slate-400 mb-1"
            >
              From Date
            </label>
            <input
              id="start-date"
              type="date"
              value={startDate}
              onChange={(e) => setStartDate(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-cyan-500"
            />
          </div>
          <div>
            <label
              htmlFor="end-date"
              className="block text-[11px] uppercase tracking-wider text-slate-400 mb-1"
            >
              To Date
            </label>
            <input
              id="end-date"
              type="date"
              value={endDate}
              onChange={(e) => setEndDate(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-cyan-500"
            />
          </div>
          <button
            type="submit"
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition-colors cursor-pointer"
          >
            <Filter className="h-3.5 w-3.5 text-cyan-400" />
            Apply Filter
          </button>
          {(startDate || endDate) && (
            <button
              type="button"
              onClick={handleClearFilters}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs font-medium text-slate-400 hover:text-slate-200 transition-colors cursor-pointer"
            >
              <X className="h-3.5 w-3.5" />
              Clear
            </button>
          )}
        </form>

        {error && (
          <div className="mb-4 rounded-lg border border-rose-500/35 bg-rose-500/10 p-3 text-xs text-rose-300">
            {error}
          </div>
        )}

        {loading ? (
          <p className="text-xs text-slate-400 py-6">
            Loading detection history...
          </p>
        ) : sessions.length === 0 ? (
          <EmptyState
            icon={History}
            badge="No Matching Sessions"
            title="No Detection Sessions Recorded"
            description="Completed detection runs, timestamps, camera sources, and category summaries will appear here once you run a Live Detection session."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs text-slate-300 border-collapse">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-500">
                  <th className="py-3 px-4 font-medium">Session</th>
                  <th className="py-3 px-4 font-medium">Started / Ended</th>
                  <th className="py-3 px-4 font-medium">Camera &amp; Model</th>
                  <th className="py-3 px-4 font-medium">Unique Objects</th>
                  <th className="py-3 px-4 font-medium">Avg Confidence</th>
                  <th className="py-3 px-4 font-medium">Avg FPS</th>
                  <th className="py-3 px-4 font-medium">Category Summary</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {sessions.map((s) => {
                  const categories = Object.entries(s.category_counts || {});
                  return (
                    <tr
                      key={s.id}
                      className="hover:bg-slate-900/50 transition-colors"
                    >
                      <td className="py-3 px-4 font-mono">
                        <span className="text-cyan-300 font-semibold">
                          #{s.id}
                        </span>
                        <span
                          className={`ml-2 px-2 py-0.5 rounded-full text-[10px] uppercase ${
                            s.status === "completed"
                              ? "bg-emerald-500/10 text-emerald-300 border border-emerald-500/25"
                              : "bg-amber-500/10 text-amber-300 border border-amber-500/25"
                          }`}
                        >
                          {s.status}
                        </span>
                      </td>
                      <td className="py-3 px-4 text-slate-300">
                        <div>{new Date(s.started_at).toLocaleString()}</div>
                        <div className="text-[11px] text-slate-500">
                          {s.ended_at
                            ? `Ended: ${new Date(s.ended_at).toLocaleTimeString()}`
                            : "In progress"}
                        </div>
                      </td>
                      <td className="py-3 px-4">
                        <div className="truncate max-w-[180px]">
                          {s.camera_source}
                        </div>
                        <div className="text-[11px] font-mono text-slate-500">
                          {s.model_name} • {s.resolution}
                        </div>
                      </td>
                      <td className="py-3 px-4 font-mono font-semibold text-white">
                        {s.unique_tracked_objects}
                        <span className="text-[11px] font-normal text-slate-500 ml-1">
                          ({s.frames_processed} frames)
                        </span>
                      </td>
                      <td className="py-3 px-4 font-mono text-emerald-400">
                        {s.avg_confidence > 0
                          ? `${(s.avg_confidence * 100).toFixed(1)}%`
                          : "—"}
                      </td>
                      <td className="py-3 px-4 font-mono text-cyan-300">
                        {s.avg_fps > 0 ? `${s.avg_fps}` : "—"}
                      </td>
                      <td className="py-3 px-4">
                        {categories.length === 0 ? (
                          <span className="text-slate-500">None</span>
                        ) : (
                          <div className="flex flex-wrap gap-1.5">
                            {categories.map(([cat, cnt]) => (
                              <span
                                key={cat}
                                className="px-2 py-0.5 rounded bg-slate-800/80 border border-slate-700 text-[11px] font-mono capitalize"
                              >
                                {cat}: {cnt}
                              </span>
                            ))}
                          </div>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </SectionCard>
    </div>
  );
}
