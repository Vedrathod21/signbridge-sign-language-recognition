/** Consent-first dataset governance: manifest validation and signer-independent splits. */
import { SeededRng } from "./synthetic.ts";

export const VALID_STATUS = new Set(["pending", "validated", "rejected"]);
export const ALLOWED_LICENSES = new Set(["CC-BY-4.0", "CC-BY-SA-4.0", "CC0-1.0", "ODbL-1.0"]);

export interface SampleRecord {
  sample_id: string;
  signer_id: string;
  label: string;
  consent_id: string | null;
  consent_given: boolean;
  license: string;
  validation_status?: string;
  validated_by?: string | null;
  region?: string | null;
}

export class DatasetManifest {
  records: SampleRecord[];

  constructor(records: SampleRecord[]) {
    this.records = records.map((r) => ({
      validation_status: "pending",
      validated_by: null,
      region: null,
      ...r,
    }));
  }

  validate(): string[] {
    const errs: string[] = [];
    const seen = new Set<string>();
    for (const r of this.records) {
      if (seen.has(r.sample_id)) {
        errs.push(`${r.sample_id}: duplicate sample_id`);
      }
      seen.add(r.sample_id);
      if (!r.consent_given || !r.consent_id) {
        errs.push(`${r.sample_id}: missing informed consent`);
      }
      if (!ALLOWED_LICENSES.has(r.license)) {
        errs.push(`${r.sample_id}: license '${r.license}' not in allowed list`);
      }
      const status = r.validation_status ?? "pending";
      if (!VALID_STATUS.has(status)) {
        errs.push(`${r.sample_id}: bad validation_status '${status}'`);
      }
      if (status === "validated" && !r.validated_by) {
        errs.push(`${r.sample_id}: validated without a named native-signer validator`);
      }
    }
    return errs;
  }

  trainable(): SampleRecord[] {
    return this.records.filter(
      (r) => r.consent_given && Boolean(r.consent_id) && r.validation_status === "validated",
    );
  }
}

export function signerSplit(
  signerIds: string[],
  testFraction = 0.3,
  seed = 0,
): { trainIdx: number[]; testIdx: number[] } {
  const uniq = Array.from(new Set(signerIds)).sort();
  if (uniq.length < 2) {
    throw new Error("need at least 2 signers for a signer-independent split");
  }
  const rng = new SeededRng(seed);
  for (let i = uniq.length - 1; i > 0; i--) {
    const j = rng.int(0, i + 1);
    [uniq[i], uniq[j]] = [uniq[j], uniq[i]];
  }
  const nTest = Math.min(Math.max(1, Math.round(uniq.length * testFraction)), uniq.length - 1);
  const testSet = new Set(uniq.slice(0, nTest));
  const trainIdx: number[] = [];
  const testIdx: number[] = [];
  signerIds.forEach((s, idx) => {
    if (testSet.has(s)) testIdx.push(idx);
    else trainIdx.push(idx);
  });
  return { trainIdx, testIdx };
}
