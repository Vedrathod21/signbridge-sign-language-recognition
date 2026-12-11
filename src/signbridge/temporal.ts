/** Dynamic-gesture recognition (DTW template matching) and stream smoothing. */
import { curlProxy, handScale } from "./landmarks.ts";
import type { HandLandmarks } from "./landmarks.ts";
import { UNKNOWN } from "./classifier.ts";

function median(vals: number[]): number {
  const s = [...vals].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 0 ? (s[mid - 1] + s[mid]) / 2 : s[mid];
}

export function sequenceFeatures(seq: HandLandmarks[]): number[][] {
  const s = Math.max(median(seq.map((f) => handScale(f))), 1e-6);
  const x0 = seq[0][0][0];
  const y0 = seq[0][0][1];
  return seq.map((f) => {
    const dx = (f[0][0] - x0) / s;
    const dy = (f[0][1] - y0) / s;
    return [dx, dy, ...curlProxy(f)];
  });
}

function euclid(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum);
}

export function dtwDistance(a: number[][], b: number[][], band = 0.5): number {
  const n = a.length;
  const m = b.length;
  const w = Math.max(Math.floor(band * Math.max(n, m)), Math.abs(n - m)) + 1;
  const D: number[][] = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(Infinity));
  D[0][0] = 0.0;
  for (let i = 1; i <= n; i++) {
    const jStart = Math.max(1, i - w);
    const jEnd = Math.min(m, i + w);
    for (let j = jStart; j <= jEnd; j++) {
      const c = euclid(a[i - 1], b[j - 1]);
      D[i][j] = c + Math.min(D[i - 1][j], D[i][j - 1], D[i - 1][j - 1]);
    }
  }
  return D[n][m] / (n + m);
}

export function resample(seq: number[][], length: number): number[][] {
  if (seq.length === length) return seq;
  const dims = seq[0].length;
  const out: number[][] = Array.from({ length }, () => new Array(dims).fill(0));
  for (let idx = 0; idx < length; idx++) {
    const pos = length === 1 ? 0 : (idx / (length - 1)) * (seq.length - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(seq.length - 1, lo + 1);
    const alpha = pos - lo;
    for (let k = 0; k < dims; k++) {
      out[idx][k] = seq[lo][k] * (1 - alpha) + seq[hi][k] * alpha;
    }
  }
  return out;
}

export class DTWGestureClassifier {
  band: number;
  rejectFactor: number;
  resampleLen: number | null;
  templates: number[][][] = [];
  labels: string[] = [];
  rejectDist = Infinity;

  constructor(band = 0.5, rejectFactor = 1.5, resampleLen: number | null = 20) {
    this.band = band;
    this.rejectFactor = rejectFactor;
    this.resampleLen = resampleLen;
  }

  private featurize(seq: HandLandmarks[]): number[][] {
    const f = sequenceFeatures(seq);
    return this.resampleLen ? resample(f, this.resampleLen) : f;
  }

  fit(sequences: HandLandmarks[][], labels: string[]): this {
    this.templates = sequences.map((s) => this.featurize(s));
    this.labels = [...labels];
    const nn: number[] = [];
    for (let i = 0; i < this.templates.length; i++) {
      let best = Infinity;
      for (let j = 0; j < this.templates.length; j++) {
        if (j !== i && this.labels[j] === this.labels[i]) {
          const d = dtwDistance(this.templates[i], this.templates[j], this.band);
          if (d < best) best = d;
        }
      }
      nn.push(Number.isFinite(best) ? best : 0.0);
    }
    this.rejectDist = Math.max(...nn) * this.rejectFactor;
    return this;
  }

  predictOne(seq: HandLandmarks[]): { label: string; confidence: number; distance: number } {
    const q = this.featurize(seq);
    const best = new Map<string, number>();
    for (let i = 0; i < this.templates.length; i++) {
      const l = this.labels[i];
      const d = dtwDistance(q, this.templates[i], this.band);
      const prev = best.get(l);
      if (prev === undefined || d < prev) best.set(l, d);
    }
    const ranked = Array.from(best.entries()).sort((a, b) => a[1] - b[1]);
    const [l1, d1] = ranked[0];
    const d2 = ranked.length > 1 ? ranked[1][1] : Infinity;
    const conf = Number.isFinite(d2) && d2 > 0 ? 1 - d1 / d2 : 1.0;
    return {
      label: d1 <= this.rejectDist ? l1 : UNKNOWN,
      confidence: conf,
      distance: d1,
    };
  }

  predict(seqs: HandLandmarks[][]): string[] {
    return seqs.map((s) => this.predictOne(s).label);
  }
}

export class PredictionSmoother {
  window: number;
  minVotes: number;
  minConf: number;
  release: number;
  private buf: Array<{ label: string; conf: number }> = [];
  private lastEmitted: string | null = null;
  private missing = 0;

  constructor(window = 7, minVotes = 5, minConf = 0.6, release = 5) {
    this.window = window;
    this.minVotes = minVotes;
    this.minConf = minConf;
    this.release = release;
  }

  update(label: string | null, conf: number): { emitted: string | null; candidate: string | number | null } {
    if (label === null) {
      this.missing += 1;
      if (this.missing >= this.release) {
        this.buf = [];
        this.lastEmitted = null;
      }
      return { emitted: null, candidate: null };
    }
    this.missing = 0;
    this.buf.push({ label, conf });
    if (this.buf.length > this.window) {
      this.buf.shift();
    }
    const counts = new Map<string, number>();
    for (const item of this.buf) {
      if (item.label !== UNKNOWN) {
        counts.set(item.label, (counts.get(item.label) ?? 0) + 1);
      }
    }
    if (counts.size === 0) {
      return { emitted: null, candidate: null };
    }
    let top = "";
    let n = 0;
    for (const [k, v] of counts.entries()) {
      if (v > n) {
        top = k;
        n = v;
      }
    }
    const confs = this.buf.filter((b) => b.label === top).map((b) => b.conf);
    const meanConf = confs.reduce((a, b) => a + b, 0) / confs.length;
    if (n >= this.minVotes && meanConf >= this.minConf && top !== this.lastEmitted) {
      this.lastEmitted = top;
      return { emitted: top, candidate: meanConf };
    }
    return { emitted: null, candidate: n >= this.minVotes ? top : null };
  }
}
