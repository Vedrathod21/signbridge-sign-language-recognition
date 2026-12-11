import React, { useState } from "react";
import type { GovernedSample, LexiconEntry } from "../types.ts";

interface Props {
  records: GovernedSample[];
  validation: {
    total: number;
    trainableCount: number;
    pendingCount: number;
    rejectedCount: number;
    errors: string[];
  } | null;
  lexicon: LexiconEntry[];
  onRefreshDatasets: () => Promise<void>;
  onRefreshLexicon: () => Promise<void>;
}

export const DatasetsView: React.FC<Props> = ({
  records,
  validation,
  lexicon,
  onRefreshDatasets,
  onRefreshLexicon,
}) => {
  const [langFilter, setLangFilter] = useState<string>("ALL");
  const [validatorId, setValidatorId] = useState("deaf_consultant_01");
  const [sampleId, setSampleId] = useState("");
  const [signerId, setSignerId] = useState("");
  const [label, setLabel] = useState("");
  const [consentId, setConsentId] = useState("");
  const [consentGiven, setConsentGiven] = useState(true);
  const [license, setLicense] = useState("CC-BY-4.0");
  const [langCode, setLangCode] = useState<"ISL" | "ASL" | "OTHER" | "SYNTHETIC_PLACEHOLDER">("ISL");
  const [region, setRegion] = useState("Maharashtra");
  const [feedback, setFeedback] = useState<string | null>(null);

  const [newGloss, setNewGloss] = useState("");
  const [newGlossText, setNewGlossText] = useState("");
  const [newGlossValidator, setNewGlossValidator] = useState("deaf_consultant_01");
  const [newGlossValidated, setNewGlossValidated] = useState(true);

  const filtered = records.filter((r) => langFilter === "ALL" || r.language_code === langFilter);

  const ingestSample = async (e: React.FormEvent) => {
    e.preventDefault();
    setFeedback(null);
    const res = await fetch("/api/datasets/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        records: [
          {
            sample_id: sampleId,
            signer_id: signerId,
            label,
            consent_id: consentId || null,
            consent_given: consentGiven,
            license,
            language_code: langCode,
            region,
            source_type: langCode === "SYNTHETIC_PLACEHOLDER" ? "synthetic" : "real_landmark",
          },
        ],
      }),
    });
    const data = await res.json();
    if (!res.ok || (data.errors && data.errors.length > 0)) {
      setFeedback(data.error || data.errors.join("; "));
    } else {
      setFeedback(`Added sample ${sampleId} (pending native-signer validation).`);
      setSampleId("");
      setLabel("");
    }
    await onRefreshDatasets();
  };

  const reviewSample = async (id: string, decision: "validated" | "rejected") => {
    setFeedback(null);
    const res = await fetch("/api/datasets/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sampleId: id, decision, validatorId }),
    });
    const data = await res.json();
    if (!res.ok) {
      setFeedback(data.error || "Review blocked");
    } else {
      setFeedback(`Sample ${id} marked ${decision} by ${validatorId}.`);
    }
    await onRefreshDatasets();
  };

  const deleteSample = async (id: string) => {
    await fetch(`/api/datasets/${encodeURIComponent(id)}`, { method: "DELETE" });
    setFeedback(`Deleted sample ${id} (consent revocation workflow).`);
    await onRefreshDatasets();
  };

  const upsertLexicon = async (e: React.FormEvent) => {
    e.preventDefault();
    await fetch("/api/lexicon", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        gloss: newGloss,
        text: newGlossText,
        validator: newGlossValidated ? newGlossValidator : null,
        validated: newGlossValidated,
        region,
      }),
    });
    setNewGloss("");
    setNewGlossText("");
    await onRefreshLexicon();
  };

  return (
    <div className="space-y-8">
      <div className="border-b border-[var(--cd-border)] pb-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-[var(--cd-ink)]">
            Dataset Governance &amp; ISL Readiness
          </h1>
          <p className="text-sm text-[var(--cd-ink-muted)]">
            Consent, open-license, language-separation, and native-signer review gates. Synthetic
            placeholder tags (HS_*, DYN_*) are blocked from ISL datasets.
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs font-mono-tabular">
          <span className="text-[var(--cd-ink-muted)]">Reviewer ID:</span>
          <input
            value={validatorId}
            onChange={(e) => setValidatorId(e.target.value)}
            className="rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface)] px-3 py-1.5 text-xs text-[var(--cd-ink)]"
          />
        </div>
      </div>

      {validation ? (
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-4">
            <div className="text-xs text-[var(--cd-ink-muted)]">Total Manifest Records</div>
            <div className="mt-1 font-mono-tabular text-2xl font-semibold text-[var(--cd-ink)]">
              {validation.total}
            </div>
          </div>
          <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-4">
            <div className="text-xs text-[var(--cd-ink-muted)]">Trainable (Consented + Validated)</div>
            <div className="mt-1 font-mono-tabular text-2xl font-semibold text-[var(--cd-success)]">
              {validation.trainableCount}
            </div>
          </div>
          <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-4">
            <div className="text-xs text-[var(--cd-ink-muted)]">Pending Signer Review</div>
            <div className="mt-1 font-mono-tabular text-2xl font-semibold text-[var(--cd-warn)]">
              {validation.pendingCount}
            </div>
          </div>
          <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-4">
            <div className="text-xs text-[var(--cd-ink-muted)]">Blocked / Unconsented</div>
            <div className="mt-1 font-mono-tabular text-2xl font-semibold text-[var(--cd-danger)]">
              {validation.rejectedCount}
            </div>
          </div>
        </div>
      ) : null}

      {feedback ? (
        <div className="rounded-xl border border-[var(--cd-accent)] bg-[var(--cd-surface)] p-3 text-xs text-[var(--cd-ink)]">
          {feedback}
        </div>
      ) : null}

      {/* Sample Ingestion Form */}
      <form
        onSubmit={ingestSample}
        className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-5 space-y-4"
      >
        <h2 className="text-sm font-semibold text-[var(--cd-ink)]">Ingest Sample Metadata</h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          <input
            required
            placeholder="Sample ID (e.g. ISL-042)"
            value={sampleId}
            onChange={(e) => setSampleId(e.target.value)}
            className="rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 text-xs text-[var(--cd-ink)]"
          />
          <input
            required
            placeholder="Signer ID (e.g. SIGNER-09)"
            value={signerId}
            onChange={(e) => setSignerId(e.target.value)}
            className="rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 text-xs text-[var(--cd-ink)]"
          />
          <input
            required
            placeholder="Sign Gloss Label"
            value={label}
            onChange={(e) => setLabel(e.target.value)}
            className="rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 text-xs text-[var(--cd-ink)]"
          />
          <input
            placeholder="Consent ID (required for training)"
            value={consentId}
            onChange={(e) => setConsentId(e.target.value)}
            className="rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 text-xs text-[var(--cd-ink)]"
          />
          <select
            value={langCode}
            onChange={(e) => setLangCode(e.target.value as typeof langCode)}
            className="rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 text-xs text-[var(--cd-ink)]"
          >
            <option value="ISL">ISL (Indian Sign Language)</option>
            <option value="ASL">ASL</option>
            <option value="OTHER">Other Sign Language</option>
            <option value="SYNTHETIC_PLACEHOLDER">Synthetic Placeholder</option>
          </select>
          <select
            value={license}
            onChange={(e) => setLicense(e.target.value)}
            className="rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 text-xs text-[var(--cd-ink)]"
          >
            <option value="CC-BY-4.0">CC-BY-4.0</option>
            <option value="CC-BY-SA-4.0">CC-BY-SA-4.0</option>
            <option value="CC0-1.0">CC0-1.0</option>
            <option value="ODbL-1.0">ODbL-1.0</option>
            <option value="PROPRIETARY">PROPRIETARY (Blocked)</option>
          </select>
          <input
            placeholder="Region (e.g. Delhi NCR)"
            value={region}
            onChange={(e) => setRegion(e.target.value)}
            className="rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 text-xs text-[var(--cd-ink)]"
          />
          <label className="inline-flex items-center gap-2 text-xs text-[var(--cd-ink)] px-2">
            <input
              type="checkbox"
              checked={consentGiven}
              onChange={(e) => setConsentGiven(e.target.checked)}
            />
            <span>Informed consent signed</span>
          </label>
        </div>
        <button
          type="submit"
          className="rounded-lg bg-[var(--cd-accent)] px-4 py-2 text-xs font-semibold text-[#030509] cursor-pointer"
        >
          Add to Manifest
        </button>
      </form>

      {/* Manifest Table */}
      <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-5 space-y-4 overflow-x-auto">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-sm font-semibold text-[var(--cd-ink)]">Dataset Manifest</h2>
          <div className="flex gap-1 p-1 rounded-lg bg-[var(--cd-surface-alt)] border border-[var(--cd-border)]">
            {["ALL", "ISL", "SYNTHETIC_PLACEHOLDER", "OTHER"].map((f) => (
              <button
                key={f}
                type="button"
                onClick={() => setLangFilter(f)}
                className={`px-2.5 py-1 text-xs rounded-md cursor-pointer ${
                  langFilter === f
                    ? "bg-[var(--cd-surface)] text-[var(--cd-ink)] font-medium"
                    : "text-[var(--cd-ink-muted)]"
                }`}
              >
                {f}
              </button>
            ))}
          </div>
        </div>
        <table className="w-full text-xs text-left border-collapse">
          <thead>
            <tr className="border-b border-[var(--cd-border)] text-[var(--cd-ink-muted)]">
              <th className="py-2 pr-3 font-medium">Sample</th>
              <th className="py-2 pr-3 font-medium">Language</th>
              <th className="py-2 pr-3 font-medium">Label</th>
              <th className="py-2 pr-3 font-medium">Consent / License</th>
              <th className="py-2 pr-3 font-medium">Status</th>
              <th className="py-2 font-medium text-right">Native-Signer Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--cd-border)]">
            {filtered.map((r) => (
              <tr key={r.sample_id}>
                <td className="py-2.5 pr-3 font-mono-tabular">
                  <div className="text-[var(--cd-ink)]">{r.sample_id}</div>
                  <div className="text-[var(--cd-ink-muted)]">{r.signer_id}</div>
                </td>
                <td className="py-2.5 pr-3 font-mono-tabular">
                  {r.language_code}
                  {r.region ? ` · ${r.region}` : ""}
                </td>
                <td className="py-2.5 pr-3 font-mono-tabular text-[var(--cd-ink)]">{r.label}</td>
                <td className="py-2.5 pr-3 font-mono-tabular text-[var(--cd-ink-muted)]">
                  {r.consent_given ? r.consent_id : "NO CONSENT"} · {r.license}
                </td>
                <td className="py-2.5 pr-3 font-mono-tabular">
                  <span
                    className={
                      r.validation_status === "validated"
                        ? "text-[var(--cd-success)]"
                        : r.validation_status === "pending"
                        ? "text-[var(--cd-warn)]"
                        : "text-[var(--cd-danger)]"
                    }
                  >
                    {r.validation_status.toUpperCase()}
                  </span>
                </td>
                <td className="py-2.5 text-right whitespace-nowrap space-x-2">
                  <button
                    type="button"
                    onClick={() => reviewSample(r.sample_id, "validated")}
                    className="text-[var(--cd-success)] hover:underline cursor-pointer"
                  >
                    Validate
                  </button>
                  <button
                    type="button"
                    onClick={() => reviewSample(r.sample_id, "rejected")}
                    className="text-[var(--cd-warn)] hover:underline cursor-pointer"
                  >
                    Reject
                  </button>
                  <button
                    type="button"
                    onClick={() => deleteSample(r.sample_id)}
                    className="text-[var(--cd-danger)] hover:underline cursor-pointer"
                  >
                    Delete
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Native-Signer Lexicon Review */}
      <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-5 space-y-4">
        <h2 className="text-sm font-semibold text-[var(--cd-ink)]">
          Lexicon Gate &amp; Gloss Validation
        </h2>
        <form onSubmit={upsertLexicon} className="grid grid-cols-1 sm:grid-cols-4 gap-3">
          <input
            required
            placeholder="Gloss (e.g. HS_CLAW)"
            value={newGloss}
            onChange={(e) => setNewGloss(e.target.value)}
            className="rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 text-xs text-[var(--cd-ink)]"
          />
          <input
            required
            placeholder="Display text"
            value={newGlossText}
            onChange={(e) => setNewGlossText(e.target.value)}
            className="rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 text-xs text-[var(--cd-ink)]"
          />
          <input
            placeholder="Validator ID"
            value={newGlossValidator}
            onChange={(e) => setNewGlossValidator(e.target.value)}
            className="rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-2 text-xs text-[var(--cd-ink)]"
          />
          <div className="flex items-center justify-between gap-2">
            <label className="inline-flex items-center gap-1.5 text-xs text-[var(--cd-ink)]">
              <input
                type="checkbox"
                checked={newGlossValidated}
                onChange={(e) => setNewGlossValidated(e.target.checked)}
              />
              <span>Validated</span>
            </label>
            <button
              type="submit"
              className="rounded-lg bg-[var(--cd-blue)] px-3 py-2 text-xs font-medium text-white cursor-pointer"
            >
              Save Gloss
            </button>
          </div>
        </form>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left border-collapse">
            <thead>
              <tr className="border-b border-[var(--cd-border)] text-[var(--cd-ink-muted)]">
                <th className="py-2 pr-3 font-medium">Gloss</th>
                <th className="py-2 pr-3 font-medium">Rendered Text</th>
                <th className="py-2 pr-3 font-medium">Validated</th>
                <th className="py-2 font-medium">Validator / Region</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--cd-border)]">
              {lexicon.map((l) => (
                <tr key={l.gloss}>
                  <td className="py-2 pr-3 font-mono-tabular text-[var(--cd-ink)]">{l.gloss}</td>
                  <td className="py-2 pr-3">{l.text}</td>
                  <td className="py-2 pr-3 font-mono-tabular">
                    <span className={l.validated ? "text-[var(--cd-success)]" : "text-[var(--cd-warn)]"}>
                      {l.validated ? "VALIDATED" : "UNVALIDATED"}
                    </span>
                  </td>
                  <td className="py-2 text-[var(--cd-ink-muted)]">
                    {l.validator || "None"} · {l.region || "Unspecified"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
