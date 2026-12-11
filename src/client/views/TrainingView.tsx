import React, { useState } from "react";
import type { EvaluationReport, ModelArchitecture, RegisteredModel } from "../types.ts";

interface Props {
  onModelTrained: () => Promise<void>;
}

const ARCHS: Array<{ id: ModelArchitecture; label: string; desc: string }> = [
  { id: "logistic", label: "Logistic Regression (L2)", desc: "Fast linear baseline over 85-d standardized features" },
  { id: "mlp", label: "MLP Neural (64x32 ReLU)", desc: "2-layer neural network trained with SGD" },
  { id: "knn", label: "k-Nearest Neighbors (k=5)", desc: "Distance-weighted local geometry baseline" },
  { id: "centroid", label: "Nearest Centroid", desc: "Ultra-fast class prototype baseline" },
  { id: "robust", label: "Robust PoseImputer + Logistic", desc: "Corruption-augmented with nearest-pose joint repair" },
];

export const TrainingView: React.FC<Props> = ({ onModelTrained }) => {
  const [architecture, setArchitecture] = useState<ModelArchitecture>("mlp");
  const [name, setName] = useState("");
  const [seed, setSeed] = useState(0);
  const [jitterScale, setJitterScale] = useState(1.0);
  const [threshold, setThreshold] = useState(0.6);
  const [testFraction, setTestFraction] = useState(0.34);
  const [training, setTraining] = useState(false);
  const [lastRun, setLastRun] = useState<{
    trainTotalMs: number;
    model: RegisteredModel;
    evaluation: EvaluationReport;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const startTraining = async (e: React.FormEvent) => {
    e.preventDefault();
    setTraining(true);
    setError(null);
    try {
      const res = await fetch("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          architecture,
          name: name.trim() || undefined,
          seed,
          jitterScale,
          threshold,
          testFraction,
          activate: true,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setError(data.error || "Training failed");
      } else {
        setLastRun(data);
        await onModelTrained();
      }
    } catch (err) {
      setError(String(err));
    } finally {
      setTraining(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-[var(--cd-border)] pb-4">
        <h1 className="text-xl font-semibold text-[var(--cd-ink)]">Training Center</h1>
        <p className="text-sm text-[var(--cd-ink-muted)]">
          Train and benchmark SignBridge classifiers on signer-independent synthetic splits and
          register versioned artifacts into the Model Registry.
        </p>
      </div>

      <form
        onSubmit={startTraining}
        className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-5 space-y-5"
      >
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div>
            <label className="block text-xs text-[var(--cd-ink-muted)] mb-1">Model Architecture</label>
            <select
              value={architecture}
              onChange={(e) => setArchitecture(e.target.value as ModelArchitecture)}
              className="w-full rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 text-xs text-[var(--cd-ink)]"
            >
              {ARCHS.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.label}
                </option>
              ))}
            </select>
            <p className="mt-1 text-[11px] text-[var(--cd-ink-muted)]">
              {ARCHS.find((a) => a.id === architecture)?.desc}
            </p>
          </div>
          <div>
            <label className="block text-xs text-[var(--cd-ink-muted)] mb-1">Experiment Name (optional)</label>
            <input
              placeholder="e.g. MLP Unseen-Signer Trial"
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="w-full rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 text-xs text-[var(--cd-ink)]"
            />
          </div>
          <div>
            <label className="block text-xs text-[var(--cd-ink-muted)] mb-1">Random Seed</label>
            <input
              type="number"
              min={0}
              max={9999}
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value) || 0)}
              className="w-full rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 font-mono-tabular text-xs text-[var(--cd-ink)]"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div>
            <label className="block text-xs text-[var(--cd-ink-muted)] mb-1">
              Landmark Jitter Scale ({jitterScale.toFixed(1)}x)
            </label>
            <input
              type="range"
              min={0.5}
              max={6.0}
              step={0.5}
              value={jitterScale}
              onChange={(e) => setJitterScale(Number(e.target.value))}
              className="w-full"
            />
          </div>
          <div>
            <label className="block text-xs text-[var(--cd-ink-muted)] mb-1">
              Unknown Rejection Threshold ({threshold.toFixed(2)})
            </label>
            <input
              type="range"
              min={0.2}
              max={0.95}
              step={0.05}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="w-full"
            />
          </div>
          <div>
            <label className="block text-xs text-[var(--cd-ink-muted)] mb-1">
              Unseen Test Signer Fraction ({(testFraction * 100).toFixed(0)}%)
            </label>
            <input
              type="range"
              min={0.2}
              max={0.5}
              step={0.02}
              value={testFraction}
              onChange={(e) => setTestFraction(Number(e.target.value))}
              className="w-full"
            />
          </div>
        </div>

        <div className="flex items-center justify-between pt-2">
          <span className="text-xs text-[var(--cd-ink-muted)]">
            Trained models are automatically tagged SYNTHETIC_PLACEHOLDER and activated for inference.
          </span>
          <button
            type="submit"
            disabled={training}
            className="rounded-lg bg-[var(--cd-accent)] px-5 py-2 text-xs font-semibold text-[#030509] cursor-pointer disabled:opacity-50"
          >
            {training ? "Training..." : "Train & Register Model"}
          </button>
        </div>
      </form>

      {error ? (
        <div className="rounded-xl border border-[var(--cd-danger)] bg-[var(--cd-surface)] p-4 text-xs text-[var(--cd-danger)]">
          {error}
        </div>
      ) : null}

      {lastRun ? (
        <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--cd-border)] pb-3">
            <div>
              <div className="text-xs text-[var(--cd-ink-muted)]">Completed Training Artifact</div>
              <div className="text-base font-semibold text-[var(--cd-ink)]">{lastRun.model.name}</div>
            </div>
            <div className="font-mono-tabular text-xs text-[var(--cd-ink-muted)]">
              Total Train+Eval: {lastRun.trainTotalMs} ms · Split:{" "}
              {lastRun.evaluation.provenance.trainSigners} train / {lastRun.evaluation.provenance.testSigners} test signers
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <div>
              <div className="text-xs text-[var(--cd-ink-muted)]">Accuracy</div>
              <div className="font-mono-tabular text-2xl font-semibold text-[var(--cd-accent)]">
                {(lastRun.evaluation.accuracy * 100).toFixed(2)}%
              </div>
            </div>
            <div>
              <div className="text-xs text-[var(--cd-ink-muted)]">Macro F1</div>
              <div className="font-mono-tabular text-2xl font-semibold text-[var(--cd-ink)]">
                {(lastRun.evaluation.macroF1 * 100).toFixed(2)}%
              </div>
            </div>
            <div>
              <div className="text-xs text-[var(--cd-ink-muted)]">Mean Frame Latency</div>
              <div className="font-mono-tabular text-2xl font-semibold text-[var(--cd-ink)]">
                {lastRun.evaluation.meanLatencyMs} ms
              </div>
            </div>
            <div>
              <div className="text-xs text-[var(--cd-ink-muted)]">Unknown Rejection</div>
              <div className="font-mono-tabular text-2xl font-semibold text-[var(--cd-ink)]">
                {(lastRun.evaluation.unknownRejectionRate * 100).toFixed(2)}%
              </div>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
};
