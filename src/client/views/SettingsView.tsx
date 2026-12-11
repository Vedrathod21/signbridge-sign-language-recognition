import React from "react";
import type { AppSettings } from "../types.ts";

interface Props {
  settings: AppSettings;
  onUpdate: (next: AppSettings) => void;
}

export const SettingsView: React.FC<Props> = ({ settings, onUpdate }) => {
  return (
    <div className="space-y-6 max-w-3xl">
      <div className="border-b border-[var(--cd-border)] pb-4">
        <h1 className="text-xl font-semibold text-[var(--cd-ink)]">Platform Settings</h1>
        <p className="text-sm text-[var(--cd-ink-muted)]">
          Configure recognition confidence gating, temporal smoothing, speech synthesis, and local
          privacy defaults.
        </p>
      </div>

      <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-6 space-y-5">
        <h2 className="text-sm font-semibold text-[var(--cd-ink)]">Recognition &amp; Smoothing</h2>

        <div>
          <div className="flex justify-between text-xs mb-1">
            <span className="text-[var(--cd-ink)]">Confidence Rejection Threshold</span>
            <span className="font-mono-tabular text-[var(--cd-accent)]">
              {settings.confidenceThreshold.toFixed(2)}
            </span>
          </div>
          <input
            type="range"
            min={0.2}
            max={0.95}
            step={0.05}
            value={settings.confidenceThreshold}
            onChange={(e) => onUpdate({ ...settings, confidenceThreshold: Number(e.target.value) })}
            className="w-full"
          />
          <p className="text-[11px] text-[var(--cd-ink-muted)] mt-1">
            Predictions below this probability are rejected as UNKNOWN to reduce false emissions.
          </p>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label className="block text-xs text-[var(--cd-ink)] mb-1">
              Smoother Sliding Window ({settings.smootherWindow} frames)
            </label>
            <input
              type="range"
              min={3}
              max={15}
              step={1}
              value={settings.smootherWindow}
              onChange={(e) =>
                onUpdate({
                  ...settings,
                  smootherWindow: Number(e.target.value),
                  smootherMinVotes: Math.min(settings.smootherMinVotes, Number(e.target.value)),
                })
              }
              className="w-full"
            />
          </div>
          <div>
            <label className="block text-xs text-[var(--cd-ink)] mb-1">
              Minimum Votes to Emit ({settings.smootherMinVotes})
            </label>
            <input
              type="range"
              min={2}
              max={settings.smootherWindow}
              step={1}
              value={settings.smootherMinVotes}
              onChange={(e) => onUpdate({ ...settings, smootherMinVotes: Number(e.target.value) })}
              className="w-full"
            />
          </div>
        </div>
      </div>

      <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-6 space-y-4">
        <h2 className="text-sm font-semibold text-[var(--cd-ink)]">Lexicon &amp; Speech</h2>

        <label className="flex items-start gap-3 text-xs text-[var(--cd-ink)] cursor-pointer">
          <input
            type="checkbox"
            checked={settings.strictLexicon}
            onChange={(e) => onUpdate({ ...settings, strictLexicon: e.target.checked })}
            className="mt-0.5"
          />
          <span>
            <strong>Strict Lexicon Mode (Recommended for Releases)</strong>
            <br />
            <span className="text-[var(--cd-ink-muted)]">
              Refuses to emit unvalidated gloss entries without a named native-signer validator.
            </span>
          </span>
        </label>

        <label className="flex items-start gap-3 text-xs text-[var(--cd-ink)] cursor-pointer">
          <input
            type="checkbox"
            checked={settings.autoSpeak}
            onChange={(e) => onUpdate({ ...settings, autoSpeak: e.target.checked })}
            className="mt-0.5"
          />
          <span>
            <strong>Auto-Speak Accepted Glosses</strong>
            <br />
            <span className="text-[var(--cd-ink-muted)]">
              Automatically triggers browser Web Speech synthesis when a validated stream sequence completes.
            </span>
          </span>
        </label>
      </div>

      <div className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-6 space-y-2">
        <h2 className="text-sm font-semibold text-[var(--cd-ink)]">Privacy &amp; Biometric Data Boundary</h2>
        <p className="text-xs text-[var(--cd-ink-muted)]">
          Camera video frames stay strictly inside browser memory. Only 21-point normalized coordinates
          are optionally sent to local inference endpoints when live MediaPipe detection is active.
        </p>
      </div>
    </div>
  );
};
