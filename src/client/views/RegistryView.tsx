import React from "react";
import type { RegisteredModel } from "../types.ts";

interface Props {
  models: RegisteredModel[];
  onActivate: (id: string) => Promise<void>;
  onDelete: (id: string) => Promise<void>;
}

export const RegistryView: React.FC<Props> = ({ models, onActivate, onDelete }) => {
  const exportMeta = (m: RegisteredModel) => {
    const blob = new Blob([JSON.stringify(m, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${m.id}.metadata.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-[var(--cd-border)] pb-4">
        <h1 className="text-xl font-semibold text-[var(--cd-ink)]">Model Registry</h1>
        <p className="text-sm text-[var(--cd-ink-muted)]">
          Manage trained static and robust recognition models, inspect dataset provenance, and
          switch the active inference model.
        </p>
      </div>

      <div className="space-y-3">
        {models.map((m) => (
          <div
            key={m.id}
            className={`rounded-xl border bg-[var(--cd-surface)] p-5 flex flex-wrap items-center justify-between gap-4 ${
              m.active ? "border-[var(--cd-accent)]" : "border-[var(--cd-border)]"
            }`}
          >
            <div className="space-y-1">
              <div className="flex items-center gap-3">
                <span className="text-sm font-semibold text-[var(--cd-ink)]">{m.name}</span>
                {m.active ? (
                  <span className="font-mono-tabular text-xs font-medium text-[var(--cd-accent)]">
                    ACTIVE
                  </span>
                ) : null}
              </div>
              <div className="font-mono-tabular text-xs text-[var(--cd-ink-muted)]">
                {m.id} · {m.architecture.toUpperCase()} v{m.version} · {m.languageCode} ·{" "}
                {m.datasetProvenance}
              </div>
              <div className="font-mono-tabular text-xs text-[var(--cd-ink)]">
                Accuracy {(m.accuracy * 100).toFixed(2)}% · Macro F1 {(m.macroF1 * 100).toFixed(2)}% ·{" "}
                Latency {m.meanLatencyMs} ms · {m.classes.length} classes
              </div>
            </div>

            <div className="flex items-center gap-2">
              {!m.active ? (
                <button
                  type="button"
                  onClick={() => onActivate(m.id)}
                  className="rounded-lg bg-[var(--cd-accent)] px-3 py-1.5 text-xs font-semibold text-[#030509] cursor-pointer"
                >
                  Activate
                </button>
              ) : null}
              <button
                type="button"
                onClick={() => exportMeta(m)}
                className="rounded-lg border border-[var(--cd-border)] px-3 py-1.5 text-xs text-[var(--cd-ink)] cursor-pointer"
              >
                Export Metadata
              </button>
              {models.length > 1 ? (
                <button
                  type="button"
                  onClick={() => onDelete(m.id)}
                  className="rounded-lg border border-[var(--cd-border)] px-3 py-1.5 text-xs text-[var(--cd-danger)] cursor-pointer"
                >
                  Remove
                </button>
              ) : null}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
