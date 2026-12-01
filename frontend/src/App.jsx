import { useEffect, useState } from "react";
import Sidebar from "./components/layout/Sidebar";
import Topbar from "./components/layout/Topbar";
import DashboardPage from "./pages/DashboardPage";
import LiveDetectionPage from "./pages/LiveDetectionPage";
import AnalyticsPage from "./pages/AnalyticsPage";
import HistoryPage from "./pages/HistoryPage";
import SettingsPage from "./pages/SettingsPage";
import { fetchBackendConfig } from "./services/api";

const DEFAULT_SETTINGS = {
  confidenceThreshold: 0.2,
  iouThreshold: 0.5,
  imgsz: 640,
  resolution: "1280x720",
  model: "yolov8s-worldv2.pt",
  frameIntervalMs: 50,
};

export default function App() {
  const [activePage, setActivePage] = useState("dashboard");
  const [settings, setSettings] = useState(DEFAULT_SETTINGS);

  useEffect(() => {
    let active = true;
    fetchBackendConfig()
      .then((cfg) => {
        if (!active || !cfg) return;
        setSettings((prev) => ({
          ...prev,
          model: cfg.model || prev.model,
          confidenceThreshold:
            cfg.confidence_threshold ?? prev.confidenceThreshold,
          iouThreshold: cfg.iou_threshold ?? prev.iouThreshold,
          imgsz: cfg.imgsz ?? prev.imgsz,
        }));
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="min-h-screen bg-[#050811] text-slate-100 flex">
      <Sidebar activePage={activePage} onNavigate={setActivePage} />

      <div className="flex-1 min-w-0 flex flex-col">
        {activePage !== "dashboard" && <Topbar activePage={activePage} />}

        <main className="flex-1 p-6 overflow-y-auto">
          <div className="max-w-7xl mx-auto">
            {activePage === "dashboard" && (
              <DashboardPage onNavigate={setActivePage} />
            )}
            {activePage === "live" && (
              <LiveDetectionPage settings={settings} />
            )}
            {activePage === "analytics" && <AnalyticsPage />}
            {activePage === "history" && <HistoryPage />}
            {activePage === "settings" && (
              <SettingsPage
                settings={settings}
                onUpdateSettings={setSettings}
              />
            )}
          </div>
        </main>
      </div>
    </div>
  );
}
