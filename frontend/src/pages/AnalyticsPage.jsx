import { useEffect, useState } from "react";
import { BarChart3, Percent, Layers, TrendingUp, Activity, Box } from "lucide-react";
import {
  BarChart,
  Bar,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";
import StatCard from "../components/ui/StatCard";
import SectionCard from "../components/ui/SectionCard";
import EmptyState from "../components/ui/EmptyState";
import { fetchAnalytics } from "../services/api";

export default function AnalyticsPage() {
  const [analytics, setAnalytics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    fetchAnalytics()
      .then((data) => {
        if (!active) return;
        setAnalytics(data);
        setError(null);
      })
      .catch((err) => {
        if (!active) return;
        setError(err.message || "Unable to load analytics");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const categoryData = analytics?.category_distribution || [];
  const trendData = analytics?.session_trends || [];
  const totalUnique = analytics?.total_unique_objects ?? 0;
  const meanConfidence =
    analytics && analytics.mean_confidence > 0
      ? `${(analytics.mean_confidence * 100).toFixed(1)}%`
      : "—";
  const meanFps =
    analytics && analytics.mean_fps > 0
      ? `${analytics.mean_fps} FPS`
      : "0.0 FPS";

  return (
    <div className="space-y-6">
      {error && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 p-4 text-xs text-rose-300">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
        <StatCard
          label="Total Objects Detected"
          value={String(totalUnique)}
          subtext="Across all recorded sessions"
          icon={Box}
          accent="cyan"
        />
        <StatCard
          label="Recorded Sessions"
          value={String(analytics?.total_sessions ?? 0)}
          subtext="Persisted in SQLite"
          icon={Activity}
          accent="cyan"
        />
        <StatCard
          label="Unique Categories"
          value={String(categoryData.length)}
          subtext={`${totalUnique} total unique objects`}
          icon={Layers}
          accent="violet"
        />
        <StatCard
          label="Mean Confidence"
          value={meanConfidence}
          subtext="Average across all detections"
          icon={Percent}
          accent="emerald"
        />
        <StatCard
          label="Average Processing FPS"
          value={meanFps}
          subtext={
            analytics?.mean_processing_ms > 0
              ? `${analytics.mean_processing_ms} ms mean latency`
              : "No processing telemetry yet"
          }
          icon={TrendingUp}
          accent="amber"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <SectionCard
          title="Category-Wise Object Counts"
          subtitle="Total unique tracked objects grouped by YOLO class"
        >
          {loading ? (
            <p className="text-xs text-slate-400">Loading analytics...</p>
          ) : categoryData.length === 0 ? (
            <EmptyState
              icon={BarChart3}
              badge="No Data Yet"
              title="No Category Statistics Available"
              description="Category-wise bar charts will appear here once detection sessions are completed and saved to SQLite."
            />
          ) : (
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={categoryData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis
                    dataKey="category"
                    stroke="#94a3b8"
                    fontSize={12}
                    tickLine={false}
                  />
                  <YAxis
                    stroke="#94a3b8"
                    fontSize={12}
                    tickLine={false}
                    allowDecimals={false}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0b1222",
                      borderColor: "#1e293b",
                      color: "#e2e8f0",
                      fontSize: "12px",
                    }}
                  />
                  <Bar
                    dataKey="count"
                    name="Unique Objects"
                    fill="#22d3ee"
                    radius={[6, 6, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </SectionCard>

        <SectionCard
          title="Confidence & Processing Trends"
          subtitle="Average confidence (%) and FPS across recent sessions"
        >
          {loading ? (
            <p className="text-xs text-slate-400">Loading trends...</p>
          ) : trendData.length === 0 ? (
            <EmptyState
              icon={Percent}
              badge="No Data Yet"
              title="No Session Trends Available"
              description="Confidence and processing FPS trends will render here after detection sessions are recorded."
            />
          ) : (
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={trendData}>
                  <defs>
                    <linearGradient id="confGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#34d399" stopOpacity={0.35} />
                      <stop offset="95%" stopColor="#34d399" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis
                    dataKey="session"
                    stroke="#94a3b8"
                    fontSize={12}
                    tickLine={false}
                  />
                  <YAxis stroke="#94a3b8" fontSize={12} tickLine={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0b1222",
                      borderColor: "#1e293b",
                      color: "#e2e8f0",
                      fontSize: "12px",
                    }}
                  />
                  <Area
                    type="monotone"
                    dataKey="avg_confidence_pct"
                    name="Avg Confidence (%)"
                    stroke="#34d399"
                    fill="url(#confGrad)"
                    strokeWidth={2}
                  />
                  <Area
                    type="monotone"
                    dataKey="avg_fps"
                    name="Avg FPS"
                    stroke="#a78bfa"
                    fill="transparent"
                    strokeWidth={2}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          )}
        </SectionCard>
      </div>
    </div>
  );
}
