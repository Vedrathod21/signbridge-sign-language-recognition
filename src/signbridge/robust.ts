/** Tracking-failure simulation and repair (synthetic corruptions and PoseImputer). */
import { mirrorLeftToRight, normalizeHand } from "./landmarks.ts";
import type { HandLandmarks, Point3 } from "./landmarks.ts";
import { StaticSignClassifier, UNKNOWN } from "./classifier.ts";
import type { PredictionResult } from "./classifier.ts";
import { SeededRng } from "./synthetic.ts";

const SKIP = new Set([0, 9]);
const VALID_INDICES = Array.from({ length: 21 }, (_, i) => i).filter((i) => !SKIP.has(i));

function cloneHand(lm: HandLandmarks): HandLandmarks {
  return lm.map(([x, y, z]) => [x, y, z]);
}

function norm3(a: Point3, b: Point3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

export function dropout(lm: HandLandmarks, rng: SeededRng, k = 4): HandLandmarks {
  const out = cloneHand(lm);
  for (const idx of rng.choice(VALID_INDICES, k)) {
    out[idx] = [NaN, NaN, NaN];
  }
  return out;
}

export function jump(lm: HandLandmarks, rng: SeededRng, k = 2, mag = 0.5): HandLandmarks {
  const out = cloneHand(lm);
  const s = norm3(out[9], out[0]);
  for (const idx of rng.choice(VALID_INDICES, k)) {
    out[idx] = [
      out[idx][0] + rng.normal(0, mag * s),
      out[idx][1] + rng.normal(0, mag * s),
      out[idx][2] + rng.normal(0, mag * s),
    ];
  }
  return out;
}

export function occludeTips(lm: HandLandmarks, rng: SeededRng, k = 2): HandLandmarks {
  const out = cloneHand(lm);
  for (const t of rng.choice([4, 8, 12, 16, 20], k)) {
    out[t] = [
      out[t - 1][0] + rng.normal(0, 1e-3),
      out[t - 1][1] + rng.normal(0, 1e-3),
      out[t - 1][2] + rng.normal(0, 1e-3),
    ];
  }
  return out;
}

export function handednessFlip(lm: HandLandmarks): HandLandmarks {
  return cloneHand(lm).map(([x, y, z]) => [1.0 - x, y, z]);
}

export function correctedForHandedness(lm: HandLandmarks, handedness: string | null): HandLandmarks {
  return handedness === "Left" ? mirrorLeftToRight(lm) : cloneHand(lm);
}

export class PoseImputer {
  cap: number;
  thr: number;
  topk: number;
  templates: HandLandmarks[] = [];

  constructor(cap = 0.6, thr = 0.45, topk = 3) {
    this.cap = cap;
    this.thr = thr;
    this.topk = topk;
  }

  fit(landmarks: HandLandmarks[]): this {
    this.templates = landmarks.map((l) => normalizeHand(l, true));
    return this;
  }

  repair(lm: HandLandmarks): { repaired: HandLandmarks | null; replacedCount: number } {
    if (!Array.isArray(lm) || lm.length !== 21) return { repaired: null, replacedCount: 0 };
    const anchorOk = [0, 9].every((idx) => lm[idx].every((v) => Number.isFinite(v)));
    if (!anchorOk || norm3(lm[9], lm[0]) < 1e-9) {
      return { repaired: null, replacedCount: 0 };
    }
    const valid = lm.map((pt) => pt.every((v) => Number.isFinite(v)));
    const q: HandLandmarks = lm.map((pt, i) => (valid[i] ? [...pt] : [...lm[0]]));
    const qn = normalizeHand(q, true);

    const costs = this.templates.map((t, ti) => {
      let c = 0;
      for (let j = 0; j < 21; j++) {
        if (valid[j]) {
          c += Math.min(norm3(t[j], qn[j]), this.cap);
        }
      }
      return { ti, c };
    });
    costs.sort((a, b) => a.c - b.c);
    const bestIndices = costs.slice(0, this.topk).map((x) => x.ti);

    const ref: HandLandmarks = Array.from({ length: 21 }, (_, j) => {
      const xs = bestIndices.map((ti) => this.templates[ti][j][0]).sort((a, b) => a - b);
      const ys = bestIndices.map((ti) => this.templates[ti][j][1]).sort((a, b) => a - b);
      const zs = bestIndices.map((ti) => this.templates[ti][j][2]).sort((a, b) => a - b);
      const mid = Math.floor(bestIndices.length / 2);
      return [xs[mid], ys[mid], zs[mid]];
    });

    let replaced = 0;
    const out = cloneHand(qn);
    for (let j = 0; j < 21; j++) {
      const resid = norm3(ref[j], qn[j]);
      if (!valid[j] || resid > this.thr) {
        out[j] = [...ref[j]];
        replaced++;
      }
    }
    return { repaired: out, replacedCount: replaced };
  }
}

export class RobustStaticClassifier {
  imputer = new PoseImputer();
  clf: StaticSignClassifier;

  constructor(threshold = 0.6) {
    this.clf = new StaticSignClassifier(threshold);
  }

  fit(landmarks: HandLandmarks[], labels: string[]): this {
    this.imputer.fit(landmarks);
    const rng = new SeededRng(0);
    const X: HandLandmarks[] = [...landmarks];
    const Y: string[] = [...labels];
    const fns = [dropout, jump, occludeTips];
    for (let i = 0; i < landmarks.length; i++) {
      const fn = fns[rng.int(0, fns.length)];
      const corrupted = fn(landmarks[i], rng);
      const { repaired } = this.imputer.repair(corrupted);
      if (repaired) {
        X.push(repaired);
        Y.push(labels[i]);
      }
    }
    this.clf.fit(X, Y);
    return this;
  }

  predictOne(lm: HandLandmarks): PredictionResult {
    const { repaired } = this.imputer.repair(lm);
    if (!repaired) return { label: UNKNOWN, confidence: 0.0, bestLabel: null };
    return this.clf.predictOne(repaired);
  }
}
