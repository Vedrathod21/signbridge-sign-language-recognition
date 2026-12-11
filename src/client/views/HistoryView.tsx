import React, { useState } from "react";
import type { HistoryItem } from "../types.ts";

interface Props {
  history: HistoryItem[];
  onClear: () => void;
}

export const HistoryView: React.FC<Props> = ({ history, onClear }) => {
  const [filter, setFilter] = useState<"all" | "accepted" | "rejected">("all");

  const filtered = history.filter((item) => {
    if (filter === "accepted") return item.accepted;
    if (filter === "rejected") return !item.accepted;
    return true;
  });

  const exportCsv = () => {
    const header = "timestamp,source,rawLabel,emittedGloss,confidence,accepted,modelName,displayText\n";
    const rows = filtered
      .map((h) =>
        [
          h.timestamp,
          h.source,
          h.rawLabel,
          h.emittedGloss ?? "",
          h.confidence.toFixed(4),
          h.accepted,
          `"${h.modelName.replace(/"/g, '""')}"`,
          `"${h.displayText.replace(/"/g, '""')}"`,
        ].join(","),
      )
      .join("\n");
    const blob = new Blob([header + rows], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "signbridge_recognition_history.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-[var(--cd-border)] pb-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-[var(--cd-ink)]">Recognition History</h1>
          <p className="text-sm text-[var(--cd-ink-muted)]">
            Local session log of stream executions and playground predictions stored in browser storage.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <div className="flex p-1 rounded-lg bg-[var(--cd-surface-alt)] border border-[var(--cd-border)]">
            {(["all", "accepted", "rejected"] as const).map((f) => (
              <button
                key={f}
                type="button"
                onClick={() => setFilter(f)}
                className={`px-3 py-1 text-xs rounded-md capitalize cursor-pointer ${
                  filter === f ? "bg-[var(--cd-surface)] text-[var(--cd-ink)] font-medium" : "text-[var(--cd-ink-muted)]"
                }`}
              >
                {f}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={exportCsv}
            disabled={filtered.length === 0}
            className="rounded-lg border border-[var(--cd-border)] px-3 py-1.5 text-xs text-[var(--cd-ink)] cursor-pointer disabled:opacity-40"
          >
            Export CSV
          </button>
          <button
            type="button"
            onClick={onClear}
            disabled={history.length === 0}
            className="rounded-lg border border-[var(--cd-border)] px-3 py-1.5 text-xs text-[var(--cd-danger)] cursor-pointer disabled:opacity-40"
          >
            Clear
          </button>
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-8 text-center">
          <p className="text-sm text-[var(--cd-ink)]">No recognition events recorded yet.</p>
          <p className="mt-1 text-xs text-[var(--cd-ink-muted)]">
            Run a stream in Live Recognition Studio or test a handshape in Model Playground to populate history.
          </p>
        </div>
      ) : (
        <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-5 overflow-x-auto">
          <table className="w-full text-xs text-left border-collapse">
            <thead>
              <tr className="border-b border-[var(--cd-border)] text-[var(--cd-ink-muted)]">
                <th className="py-2 pr-3">Timestamp</th>
                <th className="py-2 pr-3">Source</th>
                <th className="py-2 pr-3">Prediction</th>
                <th className="py-2 pr-3 text-right">Confidence</th>
                <th className="py-2 pr-3">Lexicon Gate</th>
                <th className="py-2">Output</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--cd-border)] font-mono-tabular">
              {filtered.map((item) => (
                <tr key={item.id}>
                  <td className="py-2.5 pr-3 text-[var(--cd-ink-muted)]">
                    {new Date(item.timestamp).toLocaleTimeString()}
                  </td>
                  <td className="py-2.5 pr-3">{item.source}</td>
                  <td className="py-2.5 pr-3 text-[var(--cd-ink)]">{item.rawLabel}</td>
                  <td className="py-2.5 pr-3 text-right">{(item.confidence * 100).toFixed(1)}%</td>
                  <td className="py-2.5 pr-3">
                    <span className={item.accepted ? "text-[var(--cd-success)]" : "text-[var(--cd-warn)]"}>
                      {item.accepted ? "ACCEPTED" : "BLOCKED / UNKNOWN"}
                    </span>
                  </td>
                  <td className="py-2.5 text-[var(--cd-ink-muted)]">{item.displayText}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
