import React, { useState } from "react";
import type { EvaluationReport, ModelArchitecture } from "../types.ts";

interface Props {
  theme: "dark" | "light";
}

interface LiveEvalPayload {
  static: EvaluationReport;
  dynamic: { nTrain: number; nTest: number; accuracy: number; msPerQuery: number };
  noiseSweep?: Array<{ jitterScale: number; landmarkNoiseSd: number; accuracy: number; macroF1: number; unknownRate: number }>;
  stress?: Array<{ condition: string; baseline: number; robust: number }>;
  ablation?: {
    nonmanual: { manualOnly: number; manualPlusFace: number; chance: number };
    twoHand: { rightOnly: number; bothHands: number; chance: number };
  };
}

export const EvaluationView: React.FC<Props> = ({ theme }) => {
  const [arch, setArch] = useState<ModelArchitecture>("logistic");
  const [seed, setSeed] = useState(0);
  const [running, setRunning] = useState(false);
  const [liveEval, setLiveEval] = useState<LiveEvalPayload | null>(null);
  const [viewMode, setViewMode] = useState<"charts" | "live">("charts");

  const suffix = theme === "dark" ? "dark" : "light";

  const runLiveBenchmark = async () => {
    setRunning(true);
    setViewMode("live");
    try {
      const res = await fetch("/api/evaluate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ architecture: arch, seed, jitterScale: 1.0, includeSuites: true }),
      });
      const data: LiveEvalPayload = await res.json();
      setLiveEval(data);
    } finally {
      setRunning(false);
    }
  };

  const exportReport = () => {
    if (!liveEval) return;
    const blob = new Blob([JSON.stringify(liveEval, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `signbridge_eval_${arch}_seed${seed}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-[var(--cd-border)] pb-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-[var(--cd-ink)]">Evaluation &amp; Research Center</h1>
          <p className="text-sm text-[var(--cd-ink-muted)]">
            Compare verified v0.1/v0.2 benchmark suites with live Node.js signer-independent
            evaluations, confusion matrices, stress tests, and multimodal ablations.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex p-1 rounded-lg bg-[var(--cd-surface-alt)] border border-[var(--cd-border)]">
            <button
              type="button"
              onClick={() => setViewMode("charts")}
              className={`px-3 py-1.5 text-xs rounded-md cursor-pointer ${
                viewMode === "charts" ? "bg-[var(--cd-surface)] text-[var(--cd-ink)] font-medium" : "text-[var(--cd-ink-muted)]"
              }`}
            >
              Verified Baseline Charts
            </button>
            <button
              type="button"
              onClick={() => setViewMode("live")}
              className={`px-3 py-1.5 text-xs rounded-md cursor-pointer ${
                viewMode === "live" ? "bg-[var(--cd-surface)] text-[var(--cd-ink)] font-medium" : "text-[var(--cd-ink-muted)]"
              }`}
            >
              Live Benchmark Runner
            </button>
          </div>
        </div>
      </div>

      {/* Live Benchmark Controls */}
      <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-4 flex flex-wrap items-center gap-3">
        <select
          value={arch}
          onChange={(e) => setArch(e.target.value as ModelArchitecture)}
          aria-label="Evaluation architecture"
          className="rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 text-xs text-[var(--cd-ink)]"
        >
          <option value="logistic">Logistic Regression</option>
          <option value="mlp">MLP Neural (64x32)</option>
          <option value="knn">k-Nearest Neighbors</option>
          <option value="centroid">Nearest Centroid</option>
          <option value="robust">Robust PoseImputer</option>
        </select>
        <input
          type="number"
          min={0}
          max={9999}
          value={seed}
          onChange={(e) => setSeed(Number(e.target.value) || 0)}
          aria-label="Evaluation seed"
          className="w-24 rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 font-mono-tabular text-xs text-[var(--cd-ink)]"
        />
        <button
          type="button"
          onClick={runLiveBenchmark}
          disabled={running}
          className="rounded-lg bg-[var(--cd-accent)] px-4 py-2 text-xs font-semibold text-[#030509] cursor-pointer disabled:opacity-50"
        >
          {running ? "Running Benchmark..." : "Run Full Live Benchmark"}
        </button>
        {liveEval ? (
          <button
            type="button"
            onClick={exportReport}
            className="ml-auto rounded-lg border border-[var(--cd-border)] px-3 py-2 text-xs text-[var(--cd-ink)] hover:border-[var(--cd-accent)] cursor-pointer"
          >
            Export JSON Report
          </button>
        ) : null}
      </div>

      {viewMode === "charts" ? (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-4">
            <div className="text-xs font-medium text-[var(--cd-ink-muted)] mb-2">
              Static Handshape Confusion Matrix (Synthetic Unseen Signers)
            </div>
            <img
              src={`/demo/confusion_${suffix}.png`}
              alt="Confusion matrix chart"
              referrerPolicy="no-referrer"
              className="w-full rounded-lg border border-[var(--cd-border)]"
            />
          </div>
          <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-4">
            <div className="text-xs font-medium text-[var(--cd-ink-muted)] mb-2">
              Landmark Jitter Robustness Sweep
            </div>
            <img
              src={`/demo/noise_${suffix}.png`}
              alt="Noise sweep chart"
              referrerPolicy="no-referrer"
              className="w-full rounded-lg border border-[var(--cd-border)]"
            />
          </div>
          <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-4">
            <div className="text-xs font-medium text-[var(--cd-ink-muted)] mb-2">
              Tracking-Failure Stress Test (Baseline vs PoseImputer Robust)
            </div>
            <img
              src={`/demo/stress_${suffix}.png`}
              alt="Stress test chart"
              referrerPolicy="no-referrer"
              className="w-full rounded-lg border border-[var(--cd-border)]"
            />
          </div>
          <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-4">
            <div className="text-xs font-medium text-[var(--cd-ink-muted)] mb-2">
              Non-Manual &amp; Two-Hand Feature Ablation
            </div>
            <img
              src={`/demo/ablation_${suffix}.png`}
              alt="Multimodal ablation chart"
              referrerPolicy="no-referrer"
              className="w-full rounded-lg border border-[var(--cd-border)]"
            />
          </div>
        </div>
      ) : liveEval ? (
        <div className="space-y-6">
          {/* Summary KPIs */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-4">
              <div className="text-xs text-[var(--cd-ink-muted)]">Static Accuracy</div>
              <div className="mt-1 font-mono-tabular text-2xl font-semibold text-[var(--cd-accent)]">
                {(liveEval.static.accuracy * 100).toFixed(2)}%
              </div>
              <div className="text-[11px] text-[var(--cd-ink-muted)]">
                {liveEval.static.provenance.nTest} unseen frames
              </div>
            </div>
            <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-4">
              <div className="text-xs text-[var(--cd-ink-muted)]">Macro F1 / Accepted Acc</div>
              <div className="mt-1 font-mono-tabular text-2xl font-semibold text-[var(--cd-ink)]">
                {(liveEval.static.macroF1 * 100).toFixed(1)}%
              </div>
              <div className="text-[11px] text-[var(--cd-ink-muted)]">
                Accepted: {(liveEval.static.accuracyOnAccepted * 100).toFixed(1)}%
              </div>
            </div>
            <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-4">
              <div className="text-xs text-[var(--cd-ink-muted)]">Dynamic DTW Accuracy</div>
              <div className="mt-1 font-mono-tabular text-2xl font-semibold text-[var(--cd-ink)]">
                {(liveEval.dynamic.accuracy * 100).toFixed(1)}%
              </div>
              <div className="text-[11px] text-[var(--cd-ink-muted)]">
                {liveEval.dynamic.msPerQuery} ms/query
              </div>
            </div>
            <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-4">
              <div className="text-xs text-[var(--cd-ink-muted)]">Latency / Throughput</div>
              <div className="mt-1 font-mono-tabular text-2xl font-semibold text-[var(--cd-ink)]">
                {liveEval.static.meanLatencyMs} ms
              </div>
              <div className="text-[11px] text-[var(--cd-ink-muted)]">
                {liveEval.static.throughputFps} frames/sec (Node CPU)
              </div>
            </div>
          </div>

          {/* Per-class Precision/Recall/F1 */}
          <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-5 overflow-x-auto">
            <h2 className="text-sm font-semibold text-[var(--cd-ink)] mb-3">
              Per-Class Metrics (Source: {liveEval.static.provenance.source} · Seed {liveEval.static.provenance.seed})
            </h2>
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-[var(--cd-border)] text-[var(--cd-ink-muted)]">
                  <th className="py-2 pr-3">Class</th>
                  <th className="py-2 pr-3 text-right">Support</th>
                  <th className="py-2 pr-3 text-right">Precision</th>
                  <th className="py-2 pr-3 text-right">Recall</th>
                  <th className="py-2 text-right">F1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--cd-border)] font-mono-tabular">
                {liveEval.static.perClass.map((c) => (
                  <tr key={c.label}>
                    <td className="py-2 pr-3 text-[var(--cd-ink)]">{c.label}</td>
                    <td className="py-2 pr-3 text-right">{c.support}</td>
                    <td className="py-2 pr-3 text-right">{(c.precision * 100).toFixed(1)}%</td>
                    <td className="py-2 pr-3 text-right">{(c.recall * 100).toFixed(1)}%</td>
                    <td className="py-2 text-right">{(c.f1 * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Stress & Noise Tables */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {liveEval.stress ? (
              <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-5 overflow-x-auto">
                <h2 className="text-sm font-semibold text-[var(--cd-ink)] mb-3">
                  Tracking-Failure Stress Comparison
                </h2>
                <table className="w-full text-xs text-left border-collapse">
                  <thead>
                    <tr className="border-b border-[var(--cd-border)] text-[var(--cd-ink-muted)]">
                      <th className="py-2 pr-3">Condition</th>
                      <th className="py-2 pr-3 text-right">Baseline</th>
                      <th className="py-2 text-right">Robust Imputer</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--cd-border)] font-mono-tabular">
                    {liveEval.stress.map((s) => (
                      <tr key={s.condition}>
                        <td className="py-2 pr-3">{s.condition}</td>
                        <td className="py-2 pr-3 text-right">{(s.baseline * 100).toFixed(1)}%</td>
                        <td className="py-2 text-right text-[var(--cd-accent)]">{(s.robust * 100).toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : null}

            {liveEval.noiseSweep ? (
              <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-5 overflow-x-auto">
                <h2 className="text-sm font-semibold text-[var(--cd-ink)] mb-3">
                  Noise Sweep &amp; Multimodal Ablation
                </h2>
                <table className="w-full text-xs text-left border-collapse mb-4">
                  <thead>
                    <tr className="border-b border-[var(--cd-border)] text-[var(--cd-ink-muted)]">
                      <th className="py-2 pr-3">Jitter</th>
                      <th className="py-2 pr-3 text-right">Noise SD</th>
                      <th className="py-2 pr-3 text-right">Accuracy</th>
                      <th className="py-2 text-right">Rejected</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--cd-border)] font-mono-tabular">
                    {liveEval.noiseSweep.map((n) => (
                      <tr key={n.jitterScale}>
                        <td className="py-2 pr-3">{n.jitterScale}x</td>
                        <td className="py-2 pr-3 text-right">{n.landmarkNoiseSd}</td>
                        <td className="py-2 pr-3 text-right">{(n.accuracy * 100).toFixed(1)}%</td>
                        <td className="py-2 text-right">{(n.unknownRate * 100).toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {liveEval.ablation ? (
                  <div className="border-t border-[var(--cd-border)] pt-3 text-xs font-mono-tabular space-y-1 text-[var(--cd-ink-muted)]">
                    <div>
                      Non-manual ablation: manual-only {(liveEval.ablation.nonmanual.manualOnly * 100).toFixed(1)}% vs +face{" "}
                      <span className="text-[var(--cd-accent)]">
                        {(liveEval.ablation.nonmanual.manualPlusFace * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div>
                      Two-hand ablation: right-only {(liveEval.ablation.twoHand.rightOnly * 100).toFixed(1)}% vs both-hands{" "}
                      <span className="text-[var(--cd-accent)]">
                        {(liveEval.ablation.twoHand.bothHands * 100).toFixed(1)}%
                      </span>
                    </div>
                  </div>
                ) : null}
              </div>
            ) : null}
          </div>
        </div>
      ) : (
        <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-8 text-center">
          <p className="text-sm text-[var(--cd-ink)]">No live benchmark run yet in this session.</p>
          <p className="mt-1 text-xs text-[var(--cd-ink-muted)]">
            Click &ldquo;Run Full Live Benchmark&rdquo; above to execute signer-independent evaluation,
            noise sweeps, stress testing, and multimodal ablation on Node.js.
          </p>
        </div>
      )}
    </div>
  );
};
