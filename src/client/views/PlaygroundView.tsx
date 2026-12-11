import React, { useEffect, useState } from "react";
import { HandLandmarkSvg } from "../components/HandLandmarkSvg.tsx";
import type { HandLandmarks, HistoryItem, RegisteredModel } from "../types.ts";

interface Props {
  models: RegisteredModel[];
  activeModel: RegisteredModel | undefined;
  onRecordHistory: (item: HistoryItem) => void;
}

interface PlaygroundResult {
  handshape: string;
  corruption: string;
  jitterScale: number;
  observed: HandLandmarks;
  repaired: HandLandmarks | null;
  replacedCount: number;
  quality: { valid: boolean; issues: string[]; scale: number; finiteRatio: number };
  modelName: string;
  prediction: { label: string; confidence: number; bestLabel: string | null };
  classes: string[];
  probabilities: number[];
}

const SHAPES = ["HS_OPEN", "HS_FIST", "HS_POINT", "HS_PEACE", "HS_THUMBS", "HS_PINKY", "HS_THREE", "HS_CALL", "HS_CLAW"];
const CORRUPTIONS = [
  { id: "clean", label: "Clean (uncorrupted)" },
  { id: "dropout", label: "4-point Landmark Dropout (NaN)" },
  { id: "jump", label: "2-point Tracker Jump" },
  { id: "occlusion", label: "Fingertip Occlusion" },
  { id: "flip_unlabeled", label: "Unlabeled Left/Right Flip" },
  { id: "flip_with_handedness", label: "Flip + Handedness Correction" },
];

export const PlaygroundView: React.FC<Props> = ({ models, activeModel, onRecordHistory }) => {
  const [handshape, setHandshape] = useState("HS_OPEN");
  const [corruption, setCorruption] = useState("clean");
  const [jitterScale, setJitterScale] = useState(1.0);
  const [seed, setSeed] = useState(42);
  const [modelId, setModelId] = useState<string>(activeModel?.id ?? "");
  const [result, setResult] = useState<PlaygroundResult | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!modelId && activeModel?.id) setModelId(activeModel.id);
  }, [activeModel, modelId]);

  const runSample = async () => {
    setLoading(true);
    try {
      const res = await fetch("/api/playground/sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ handshape, corruption, jitterScale, seed, modelId }),
      });
      const data: PlaygroundResult = await res.json();
      setResult(data);
      onRecordHistory({
        id: `pg-${Date.now()}`,
        timestamp: new Date().toISOString(),
        source: "playground",
        rawLabel: data.prediction.label,
        emittedGloss: data.prediction.label,
        confidence: data.prediction.confidence,
        accepted: data.prediction.label !== "UNKNOWN",
        displayText: `${data.handshape} (${data.corruption}) -> ${data.prediction.label}`,
        modelName: data.modelName,
      });
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    runSample();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="space-y-6">
      <div className="border-b border-[var(--cd-border)] pb-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-[var(--cd-ink)]">Model Playground</h1>
          <p className="text-sm text-[var(--cd-ink-muted)]">
            Test single-frame inference, tracking-failure corruptions, PoseImputer repair, and class probability calibration.
          </p>
        </div>
        <button
          type="button"
          onClick={runSample}
          disabled={loading}
          className="rounded-lg bg-[var(--cd-accent)] px-4 py-2 text-xs font-semibold text-[#030509] whitespace-nowrap cursor-pointer disabled:opacity-50"
        >
          {loading ? "Running..." : "Run Inference"}
        </button>
      </div>

      {/* Controls */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-4 rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-5">
        <div>
          <label className="block text-xs text-[var(--cd-ink-muted)] mb-1">Synthetic Handshape</label>
          <select
            value={handshape}
            onChange={(e) => setHandshape(e.target.value)}
            className="w-full rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 text-xs text-[var(--cd-ink)]"
          >
            {SHAPES.map((s) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
        </div>
        <div>
          <label className="block text-xs text-[var(--cd-ink-muted)] mb-1">Tracking Stress</label>
          <select
            value={corruption}
            onChange={(e) => setCorruption(e.target.value)}
            className="w-full rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 text-xs text-[var(--cd-ink)]"
          >
            {CORRUPTIONS.map((c) => (
              <option key={c.id} value={c.id}>{c.label}</option>
            ))}
          </select>
        </div>
        <div>
          <label className="block text-xs text-[var(--cd-ink-muted)] mb-1">Model</label>
          <select
            value={modelId}
            onChange={(e) => setModelId(e.target.value)}
            className="w-full rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 text-xs text-[var(--cd-ink)]"
          >
            {models.map((m) => (
              <option key={m.id} value={m.id}>{m.name}</option>
            ))}
          </select>
        </div>
        <div>
          <label className="block text-xs text-[var(--cd-ink-muted)] mb-1">
            Jitter Scale ({jitterScale.toFixed(1)}x)
          </label>
          <input
            type="range"
            min={0.5}
            max={6.0}
            step={0.5}
            value={jitterScale}
            onChange={(e) => setJitterScale(Number(e.target.value))}
            className="w-full mt-2"
          />
        </div>
        <div>
          <label className="block text-xs text-[var(--cd-ink-muted)] mb-1">Signer Seed</label>
          <input
            type="number"
            value={seed}
            onChange={(e) => setSeed(Number(e.target.value) || 0)}
            className="w-full rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 font-mono-tabular text-xs text-[var(--cd-ink)]"
          />
        </div>
      </div>

      {result ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-6 rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-[var(--cd-ink)]">Observed vs PoseImputer Repair</h2>
              <span className="font-mono-tabular text-xs text-[var(--cd-ink-muted)]">
                Joints repaired: {result.replacedCount} · Finite: {(result.quality.finiteRatio * 100).toFixed(0)}%
              </span>
            </div>
            <div className="flex flex-wrap gap-6 justify-around">
              <HandLandmarkSvg landmarks={result.observed} title="Observed Input" size={210} />
              <HandLandmarkSvg
                landmarks={result.repaired}
                title="PoseImputer Normalized"
                normalized
                size={210}
              />
            </div>
            {result.quality.issues.length > 0 ? (
              <div className="text-xs text-[var(--cd-warn)]">
                Quality diagnostics: {result.quality.issues.join("; ")}
              </div>
            ) : (
              <div className="text-xs text-[var(--cd-success)]">
                Quality diagnostics: All 21 landmarks finite and geometrically well-scaled.
              </div>
            )}
          </div>

          <div className="lg:col-span-6 rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-5 space-y-4">
            <div className="flex items-baseline justify-between border-b border-[var(--cd-border)] pb-3">
              <div>
                <div className="text-xs text-[var(--cd-ink-muted)]">Classification Output</div>
                <div className="mt-1 font-mono-tabular text-2xl font-semibold text-[var(--cd-accent)]">
                  {result.prediction.label}
                </div>
              </div>
              <div className="text-right font-mono-tabular text-xs text-[var(--cd-ink-muted)]">
                <div>Confidence: {(result.prediction.confidence * 100).toFixed(1)}%</div>
                <div>Ground truth: {result.handshape}</div>
              </div>
            </div>

            <div className="space-y-2">
              {result.classes.map((cls, idx) => {
                const p = result.probabilities[idx] ?? 0;
                return (
                  <div key={cls} className="space-y-1">
                    <div className="flex justify-between font-mono-tabular text-xs">
                      <span className={cls === result.handshape ? "font-semibold text-[var(--cd-accent)]" : "text-[var(--cd-ink)]"}>
                        {cls}
                      </span>
                      <span className="text-[var(--cd-ink-muted)]">{(p * 100).toFixed(1)}%</span>
                    </div>
                    <div className="h-2 w-full rounded-full bg-[var(--cd-surface-alt)] overflow-hidden">
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${Math.min(100, p * 100)}%`,
                          backgroundColor: cls === result.prediction.label ? "var(--cd-accent)" : "var(--cd-blue)",
                        }}
                      />
                    </div>
                  </div>
                );
              })}
              {result.probabilities.length === 0 ? (
                <p className="text-xs text-[var(--cd-ink-muted)]">
                  Model rejected corrupted input cleanly (UNKNOWN, 0.0% confidence). Switch to the Robust PoseImputer model to recover dropped joints.
                </p>
              ) : null}
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
};
