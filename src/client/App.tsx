import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BookOpen,
  Compass,
  Database,
  FlaskConical,
  History,
  Layers,
  LayoutDashboard,
  Menu,
  Moon,
  Settings,
  Sliders,
  Sun,
  Video,
  X,
} from "lucide-react";
import type {
  AppSettings,
  GovernedSample,
  HistoryItem,
  LexiconEntry,
  NavSection,
  RegisteredModel,
} from "./types.ts";
import { DashboardView } from "./views/DashboardView.tsx";
import { LiveStudioView } from "./views/LiveStudioView.tsx";
import { ExplorerView } from "./views/ExplorerView.tsx";
import { PlaygroundView } from "./views/PlaygroundView.tsx";
import { DatasetsView } from "./views/DatasetsView.tsx";
import { TrainingView } from "./views/TrainingView.tsx";
import { EvaluationView } from "./views/EvaluationView.tsx";
import { RegistryView } from "./views/RegistryView.tsx";
import { HistoryView } from "./views/HistoryView.tsx";
import { SettingsView } from "./views/SettingsView.tsx";
import { DocsView } from "./views/DocsView.tsx";

const NAV_ITEMS: Array<{ id: NavSection; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "studio", label: "Live Studio", icon: Video },
  { id: "explorer", label: "Gesture Explorer", icon: Compass },
  { id: "playground", label: "Model Playground", icon: FlaskConical },
  { id: "datasets", label: "Dataset Manager", icon: Database },
  { id: "training", label: "Training Center", icon: Sliders },
  { id: "evaluation", label: "Evaluation Center", icon: Activity },
  { id: "history", label: "Recognition History", icon: History },
  { id: "registry", label: "Model Registry", icon: Layers },
  { id: "settings", label: "Settings", icon: Settings },
  { id: "docs", label: "Documentation", icon: BookOpen },
];

const DEFAULT_SETTINGS: AppSettings = {
  strictLexicon: false,
  confidenceThreshold: 0.6,
  smootherWindow: 7,
  smootherMinVotes: 5,
  speechRate: 1.0,
  speechVoice: "",
  autoSpeak: false,
};

export const App: React.FC = () => {
  const [section, setSection] = useState<NavSection>("dashboard");
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [models, setModels] = useState<RegisteredModel[]>([]);
  const [datasets, setDatasets] = useState<GovernedSample[]>([]);
  const [datasetValidation, setDatasetValidation] = useState<{
    total: number;
    trainableCount: number;
    pendingCount: number;
    rejectedCount: number;
    errors: string[];
  } | null>(null);
  const [lexicon, setLexicon] = useState<LexiconEntry[]>([]);
  const [baselineResults, setBaselineResults] = useState<Record<string, unknown> | null>(null);
  const [cameraStatus, setCameraStatus] = useState<string>("Inactive");

  const [settings, setSettings] = useState<AppSettings>(() => {
    try {
      const saved = localStorage.getItem("cd_signbridge_settings");
      return saved ? { ...DEFAULT_SETTINGS, ...JSON.parse(saved) } : DEFAULT_SETTINGS;
    } catch {
      return DEFAULT_SETTINGS;
    }
  });

  const [history, setHistory] = useState<HistoryItem[]>(() => {
    try {
      const saved = localStorage.getItem("cd_signbridge_history");
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  });

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark") root.classList.add("dark");
    else root.classList.remove("dark");
  }, [theme]);

  const refreshModels = useCallback(async () => {
    const res = await fetch("/api/models");
    const data = await res.json();
    setModels(data.models ?? []);
  }, []);

  const refreshDatasets = useCallback(async () => {
    const res = await fetch("/api/datasets");
    const data = await res.json();
    setDatasets(data.records ?? []);
    setDatasetValidation(data.validation ?? null);
  }, []);

  const refreshLexicon = useCallback(async () => {
    const res = await fetch("/api/lexicon");
    const data = await res.json();
    setLexicon(data.entries ?? []);
  }, []);

  useEffect(() => {
    refreshModels();
    refreshDatasets();
    refreshLexicon();
    fetch("/api/results")
      .then((r) => r.json())
      .then(setBaselineResults)
      .catch(() => {});
  }, [refreshModels, refreshDatasets, refreshLexicon]);

  const activeModel = models.find((m) => m.active) ?? models[0];
  const currentNav = NAV_ITEMS.find((n) => n.id === section) ?? NAV_ITEMS[0];

  const handleUpdateSettings = (next: AppSettings) => {
    setSettings(next);
    try {
      localStorage.setItem("cd_signbridge_settings", JSON.stringify(next));
    } catch {
      // Ignore storage failure
    }
  };

  const handleRecordHistory = (item: HistoryItem) => {
    setHistory((prev) => {
      const next = [item, ...prev].slice(0, 100);
      try {
        localStorage.setItem("cd_signbridge_history", JSON.stringify(next));
      } catch {
        // Ignore storage failure
      }
      return next;
    });
  };

  const handleClearHistory = () => {
    setHistory([]);
    try {
      localStorage.removeItem("cd_signbridge_history");
    } catch {
      // Ignore storage failure
    }
  };

  const handleActivateModel = async (id: string) => {
    await fetch("/api/models/activate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id }),
    });
    await refreshModels();
  };

  const handleDeleteModel = async (id: string) => {
    await fetch(`/api/models/${encodeURIComponent(id)}`, { method: "DELETE" });
    await refreshModels();
  };

  return (
    <div className="min-h-screen flex bg-[var(--cd-canvas)] text-[var(--cd-ink)]">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:w-64 lg:flex-col border-r border-[var(--cd-border)] bg-[var(--cd-surface)] shrink-0">
        <div className="h-14 px-5 flex items-center border-b border-[var(--cd-border)]">
          <span className="font-mono-tabular text-xs font-medium tracking-[0.22em] uppercase text-[var(--cd-ink)] whitespace-nowrap">
            Cloud Dynasty
          </span>
        </div>
        <nav className="flex-1 p-3 space-y-1 overflow-y-auto" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = section === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setSection(item.id)}
                className={`w-full flex items-center gap-3 px-3 py-2 rounded-lg text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                  active
                    ? "bg-[var(--cd-surface-alt)] text-[var(--cd-accent)]"
                    : "text-[var(--cd-ink-muted)] hover:text-[var(--cd-ink)] hover:bg-[var(--cd-surface-alt)]"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>
        <div className="p-4 border-t border-[var(--cd-border)] text-[11px] text-[var(--cd-ink-muted)]">
          SignBridge · Beyond Boundaries. Beyond Time.
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen ? (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div className="w-64 bg-[var(--cd-surface)] border-r border-[var(--cd-border)] p-4 flex flex-col">
            <div className="flex items-center justify-between mb-4">
              <span className="font-mono-tabular text-xs font-medium tracking-[0.2em] uppercase">
                Cloud Dynasty
              </span>
              <button
                type="button"
                onClick={() => setMobileMenuOpen(false)}
                aria-label="Close navigation"
                className="p-1.5 rounded-lg border border-[var(--cd-border)] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <nav className="space-y-1 flex-1 overflow-y-auto">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = section === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setSection(item.id);
                      setMobileMenuOpen(false);
                    }}
                    className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-xs font-medium cursor-pointer ${
                      active
                        ? "bg-[var(--cd-surface-alt)] text-[var(--cd-accent)]"
                        : "text-[var(--cd-ink-muted)]"
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </div>
          <div
            className="flex-1 bg-black/50"
            onClick={() => setMobileMenuOpen(false)}
            aria-hidden="true"
          />
        </div>
      ) : null}

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Bar Contract: Breadcrumb — Nav/Theme — Primary CTA */}
        <header className="h-14 sticky top-0 z-20 border-b border-[var(--cd-border)] bg-[var(--cd-surface)]/95 backdrop-blur px-4 lg:px-8 flex items-center justify-between gap-8">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation"
              className="lg:hidden p-2 rounded-lg border border-[var(--cd-border)] cursor-pointer"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div className="text-xs font-medium text-[var(--cd-ink-muted)] truncate whitespace-nowrap">
              SignBridge <span className="mx-1.5">/</span>{" "}
              <span className="text-[var(--cd-ink)]">{currentNav.label}</span>
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
              aria-label="Toggle light or dark theme"
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--cd-border)] px-3 py-1.5 text-xs text-[var(--cd-ink)] hover:border-[var(--cd-accent)] whitespace-nowrap shrink-0 cursor-pointer"
            >
              {theme === "dark" ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
              <span>{theme === "dark" ? "Light" : "Dark"}</span>
            </button>
            <button
              type="button"
              onClick={() => setSection("studio")}
              className="rounded-lg bg-[var(--cd-accent)] px-3.5 py-1.5 text-xs font-semibold text-[#030509] whitespace-nowrap shrink-0 cursor-pointer"
            >
              Live Studio
            </button>
          </div>
        </header>

        <main className="flex-1 p-5 lg:p-8 max-w-[1280px] w-full mx-auto">
          {section === "dashboard" ? (
            <DashboardView
              theme={theme}
              activeModel={activeModel}
              modelCount={models.length}
              datasetSummary={datasetValidation}
              baselineResults={baselineResults as never}
              cameraStatus={cameraStatus}
              onNavigate={setSection}
            />
          ) : null}
          {section === "studio" ? (
            <LiveStudioView
              activeModel={activeModel}
              settings={settings}
              onCameraStatusChange={setCameraStatus}
              onRecordHistory={handleRecordHistory}
            />
          ) : null}
          {section === "explorer" ? <ExplorerView /> : null}
          {section === "playground" ? (
            <PlaygroundView
              models={models}
              activeModel={activeModel}
              onRecordHistory={handleRecordHistory}
            />
          ) : null}
          {section === "datasets" ? (
            <DatasetsView
              records={datasets}
              validation={datasetValidation}
              lexicon={lexicon}
              onRefreshDatasets={refreshDatasets}
              onRefreshLexicon={refreshLexicon}
            />
          ) : null}
          {section === "training" ? <TrainingView onModelTrained={refreshModels} /> : null}
          {section === "evaluation" ? <EvaluationView theme={theme} /> : null}
          {section === "history" ? <HistoryView history={history} onClear={handleClearHistory} /> : null}
          {section === "registry" ? (
            <RegistryView
              models={models}
              onActivate={handleActivateModel}
              onDelete={handleDeleteModel}
            />
          ) : null}
          {section === "settings" ? <SettingsView settings={settings} onUpdate={handleUpdateSettings} /> : null}
          {section === "docs" ? <DocsView /> : null}
        </main>
      </div>
    </div>
  );
};
