/** Dataset governance, CSV/JSON ingestion, language separation (ISL vs synthetic), and native-signer review workflow. */
import fs from "node:fs";
import path from "node:path";
import { ALLOWED_LICENSES, DatasetManifest, VALID_STATUS, type SampleRecord } from "./governance.ts";
import { Lexicon, type LexiconEntry } from "./sentence.ts";

export type LanguageCode = "SYNTHETIC_PLACEHOLDER" | "ISL" | "ASL" | "OTHER";

export interface GovernedSample extends SampleRecord {
  language_code: LanguageCode;
  source_type: "synthetic" | "real_landmark" | "real_video";
  review_notes?: string;
  created_at: string;
}

export class DatasetManager {
  private records: GovernedSample[] = [];
  private auditLog: Array<{ timestamp: string; action: string; sampleId: string; actor: string }> = [];

  constructor() {
    this.seedDemoManifest();
  }

  private seedDemoManifest(): void {
    const now = new Date().toISOString();
    this.records = [
      {
        sample_id: "SYNTH-001",
        signer_id: "S00",
        label: "HS_OPEN",
        consent_id: "SYNTH-FIXTURE",
        consent_given: true,
        license: "CC0-1.0",
        validation_status: "validated",
        validated_by: "SYNTHETIC_GENERATOR_ONLY",
        region: "N/A (synthetic)",
        language_code: "SYNTHETIC_PLACEHOLDER",
        source_type: "synthetic",
        review_notes: "Kinematic test fixture — not an ISL sign",
        created_at: now,
      },
      {
        sample_id: "SYNTH-002",
        signer_id: "S01",
        label: "HS_FIST",
        consent_id: "SYNTH-FIXTURE",
        consent_given: true,
        license: "CC0-1.0",
        validation_status: "validated",
        validated_by: "SYNTHETIC_GENERATOR_ONLY",
        region: "N/A (synthetic)",
        language_code: "SYNTHETIC_PLACEHOLDER",
        source_type: "synthetic",
        review_notes: "Kinematic test fixture — not an ISL sign",
        created_at: now,
      },
      {
        sample_id: "ISL-DRAFT-101",
        signer_id: "VOL-DEL-04",
        label: "NAMASTE_GREETING",
        consent_id: "CONSENT-2026-041",
        consent_given: true,
        license: "CC-BY-4.0",
        validation_status: "pending",
        validated_by: null,
        region: "Delhi NCR",
        language_code: "ISL",
        source_type: "real_landmark",
        review_notes: "Awaiting native-signer Deaf consultant validation before training eligibility",
        created_at: now,
      },
      {
        sample_id: "UNCONSENTED-999",
        signer_id: "ANON-99",
        label: "HS_CLAW",
        consent_id: null,
        consent_given: false,
        license: "PROPRIETARY",
        validation_status: "rejected",
        validated_by: null,
        region: null,
        language_code: "OTHER",
        source_type: "real_landmark",
        review_notes: "Blocked by governance gate: missing informed consent and disallowed license",
        created_at: now,
      },
    ];
  }

  list(): GovernedSample[] {
    return this.records;
  }

  getAuditLog() {
    return this.auditLog.slice(-50).reverse();
  }

  validateAll() {
    const manifest = new DatasetManifest(this.records);
    const errors = manifest.validate();
    const extraErrors: string[] = [];
    for (const r of this.records) {
      if (r.language_code === "ISL" && (r.label.startsWith("HS_") || r.label.startsWith("DYN_"))) {
        extraErrors.push(`${r.sample_id}: synthetic placeholder label '${r.label}' cannot be tagged as ISL`);
      }
    }
    const allErrors = [...errors, ...extraErrors];
    return {
      total: this.records.length,
      trainableCount: manifest.trainable().filter((r) => {
        const full = r as GovernedSample;
        return !(full.language_code === "ISL" && (full.label.startsWith("HS_") || full.label.startsWith("DYN_")));
      }).length,
      pendingCount: this.records.filter((r) => r.validation_status === "pending").length,
      rejectedCount: this.records.filter((r) => r.validation_status === "rejected" || !r.consent_given).length,
      errors: allErrors,
      allowedLicenses: Array.from(ALLOWED_LICENSES),
      validStatuses: Array.from(VALID_STATUS),
    };
  }

  ingestRecords(incoming: Partial<GovernedSample>[]): { added: number; errors: string[] } {
    const errors: string[] = [];
    let added = 0;
    const existingIds = new Set(this.records.map((r) => r.sample_id));
    for (const item of incoming) {
      const sampleId = String(item.sample_id ?? "").trim();
      if (!sampleId) {
        errors.push("Skipped row with empty sample_id");
        continue;
      }
      if (existingIds.has(sampleId)) {
        errors.push(`${sampleId}: duplicate sample_id`);
        continue;
      }
      const label = String(item.label ?? "").trim();
      const lang = (item.language_code ?? "OTHER") as LanguageCode;
      if (lang === "ISL" && (label.startsWith("HS_") || label.startsWith("DYN_"))) {
        errors.push(`${sampleId}: synthetic placeholder '${label}' rejected for ISL language code`);
        continue;
      }
      const rec: GovernedSample = {
        sample_id: sampleId,
        signer_id: String(item.signer_id ?? "UNKNOWN_SIGNER").trim(),
        label: label || "UNLABELED",
        consent_id: item.consent_id ? String(item.consent_id).trim() : null,
        consent_given: Boolean(item.consent_given),
        license: String(item.license ?? "UNSPECIFIED").trim(),
        validation_status: item.validation_status ?? "pending",
        validated_by: item.validated_by ? String(item.validated_by).trim() : null,
        region: item.region ? String(item.region).trim() : null,
        language_code: lang,
        source_type: item.source_type ?? "real_landmark",
        review_notes: item.review_notes ? String(item.review_notes).slice(0, 240) : undefined,
        created_at: new Date().toISOString(),
      };
      this.records.push(rec);
      existingIds.add(sampleId);
      added++;
      this.auditLog.push({
        timestamp: new Date().toISOString(),
        action: "INGEST_SAMPLE",
        sampleId,
        actor: "dataset_api",
      });
    }
    return { added, errors };
  }

  reviewSample(sampleId: string, decision: "validated" | "rejected", validatorId: string, region?: string, notes?: string): GovernedSample | null {
    const rec = this.records.find((r) => r.sample_id === sampleId);
    if (!rec) return null;
    if (decision === "validated" && (!rec.consent_given || !rec.consent_id || !ALLOWED_LICENSES.has(rec.license))) {
      return null;
    }
    rec.validation_status = decision;
    rec.validated_by = validatorId;
    if (region) rec.region = region;
    if (notes) rec.review_notes = notes;
    this.auditLog.push({
      timestamp: new Date().toISOString(),
      action: decision === "validated" ? "APPROVE_SAMPLE" : "REJECT_SAMPLE",
      sampleId,
      actor: validatorId,
    });
    return rec;
  }

  deleteSample(sampleId: string, actor = "consent_revocation"): boolean {
    const idx = this.records.findIndex((r) => r.sample_id === sampleId);
    if (idx === -1) return false;
    this.records.splice(idx, 1);
    this.auditLog.push({
      timestamp: new Date().toISOString(),
      action: "DELETE_SAMPLE",
      sampleId,
      actor,
    });
    return true;
  }
}

export class LexiconManager {
  lexicon: Lexicon;

  constructor(rootDir: string) {
    const lexPath = path.join(rootDir, "data", "lexicon_demo.json");
    if (fs.existsSync(lexPath)) {
      this.lexicon = Lexicon.fromJson(lexPath);
    } else {
      this.lexicon = new Lexicon({});
    }
  }

  list(): Array<{ gloss: string } & LexiconEntry> {
    return Object.entries(this.lexicon.entries).map(([gloss, entry]) => ({
      gloss,
      ...entry,
    }));
  }

  upsertEntry(gloss: string, entry: LexiconEntry): void {
    this.lexicon.entries[gloss] = {
      text: entry.text,
      validated: Boolean(entry.validated && entry.validator),
      validator: entry.validator,
      region: entry.region,
    };
  }
}
