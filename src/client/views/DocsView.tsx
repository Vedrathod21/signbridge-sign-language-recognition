import React from "react";

export const DocsView: React.FC = () => {
  return (
    <div className="space-y-6 max-w-4xl">
      <div className="border-b border-[var(--cd-border)] pb-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-[var(--cd-ink)]">Documentation &amp; Architecture</h1>
          <p className="text-sm text-[var(--cd-ink-muted)]">
            Technical reference, API endpoints, governance standards, and downloadable project reports.
          </p>
        </div>
        <div className="flex gap-2">
          <a
            href="/docs/CloudDynasty_SignBridge_Report.pdf"
            target="_blank"
            rel="noreferrer"
            className="rounded-lg border border-[var(--cd-accent)] px-3 py-1.5 text-xs font-medium text-[var(--cd-accent)]"
          >
            Download PDF Report
          </a>
          <a
            href="/docs/CloudDynasty_SignBridge_Report.docx"
            download
            className="rounded-lg border border-[var(--cd-border)] px-3 py-1.5 text-xs text-[var(--cd-ink)]"
          >
            Download DOCX Report
          </a>
        </div>
      </div>

      <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-6 space-y-3">
        <h2 className="text-base font-semibold text-[var(--cd-ink)]">1. Feature &amp; Model Architecture</h2>
        <p className="text-sm text-[var(--cd-ink-muted)]">
          Hand landmarks (21x3) are wrist-centered, normalized by wrist-to-middle-MCP distance, and
          optionally aligned in-plane to produce an 85-dimensional feature vector (60 coordinates, 10
          fingertip pairwise distances, 15 joint angles). Two-hand and non-manual cues combine 176-d
          two-hand geometry with 7-d face expression ratios and 8-d upper-body shoulder-relative wrist
          positions.
        </p>
        <p className="text-sm text-[var(--cd-ink-muted)]">
          The modular model registry supports L2 Logistic Regression, 2-layer ReLU MLP, distance-weighted
          k-NN, Nearest Centroid, and PoseImputer-augmented robust classification, alongside Sakoe-Chiba
          banded Dynamic Time Warping (DTW) for temporal sequences.
        </p>
      </div>

      <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-6 overflow-x-auto">
        <h2 className="text-base font-semibold text-[var(--cd-ink)] mb-3">2. REST API Endpoints</h2>
        <table className="w-full text-xs text-left border-collapse">
          <thead>
            <tr className="border-b border-[var(--cd-border)] text-[var(--cd-ink-muted)]">
              <th className="py-2 pr-3">Method &amp; Path</th>
              <th className="py-2">Description</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--cd-border)] font-mono-tabular">
            <tr><td className="py-2 pr-3 text-[var(--cd-accent)]">GET /api/health</td><td className="py-2 font-sans text-[var(--cd-ink-muted)]">Server health and active model status</td></tr>
            <tr><td className="py-2 pr-3 text-[var(--cd-accent)]">GET /api/models</td><td className="py-2 font-sans text-[var(--cd-ink-muted)]">List registered models and metadata</td></tr>
            <tr><td className="py-2 pr-3 text-[var(--cd-accent)]">POST /api/train</td><td className="py-2 font-sans text-[var(--cd-ink-muted)]">Train and benchmark a classifier on signer-independent split</td></tr>
            <tr><td className="py-2 pr-3 text-[var(--cd-accent)]">POST /api/predict</td><td className="py-2 font-sans text-[var(--cd-ink-muted)]">Classify a validated (21, 3) landmark frame with quality metrics</td></tr>
            <tr><td className="py-2 pr-3 text-[var(--cd-accent)]">POST /api/predict/sequence</td><td className="py-2 font-sans text-[var(--cd-ink-muted)]">Classify a dynamic gesture frame sequence via DTW</td></tr>
            <tr><td className="py-2 pr-3 text-[var(--cd-accent)]">POST /api/evaluate</td><td className="py-2 font-sans text-[var(--cd-ink-muted)]">Execute live confusion, noise sweep, stress, and ablation evaluations</td></tr>
            <tr><td className="py-2 pr-3 text-[var(--cd-accent)]">GET/POST /api/datasets</td><td className="py-2 font-sans text-[var(--cd-ink-muted)]">Inspect, ingest, and native-signer-validate dataset records</td></tr>
            <tr><td className="py-2 pr-3 text-[var(--cd-accent)]">GET/POST /api/lexicon</td><td className="py-2 font-sans text-[var(--cd-ink-muted)]">Manage gloss entries and native-signer validation status</td></tr>
          </tbody>
        </table>
      </div>

      <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-6 space-y-2">
        <h2 className="text-base font-semibold text-[var(--cd-ink)]">3. Consent, Licensing &amp; ISL Readiness</h2>
        <p className="text-sm text-[var(--cd-ink-muted)]">
          No sample may enter a release model without an explicit consent ID, an allowed open license
          (CC-BY-4.0, CC-BY-SA-4.0, CC0-1.0, ODbL-1.0), and a named native-signer validator. Synthetic
          placeholder classes (HS_*, DYN_*) are programmatically prevented from being labeled as Indian
          Sign Language.
        </p>
      </div>
    </div>
  );
};
