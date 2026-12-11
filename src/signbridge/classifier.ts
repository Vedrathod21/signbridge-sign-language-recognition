/** Static handshape classifier with confidence thresholding and open-set rejection. */
import { handFeatures, FEATURE_DIM } from "./landmarks.ts";
import type { HandLandmarks } from "./landmarks.ts";

export const UNKNOWN = "UNKNOWN";

export interface PredictionResult {
  label: string;
  confidence: number;
  bestLabel: string | null;
}

export class StaticSignClassifier {
  threshold: number;
  align: boolean;
  cReg: number;
  classes: string[] | null = null;
  private mean: number[] = [];
  private scale: number[] = [];
  private weights: number[][] = [];
  private biases: number[] = [];

  constructor(threshold = 0.6, align = true, cReg = 1.0) {
    this.threshold = threshold;
    this.align = align;
    this.cReg = cReg;
  }

  private extractMatrix(landmarks: HandLandmarks[]): number[][] {
    return landmarks.map((l) => handFeatures(l, this.align));
  }

  private standardizeRow(x: number[]): number[] {
    return x.map((v, j) => (v - this.mean[j]) / this.scale[j]);
  }

  fit(landmarks: HandLandmarks[], labels: string[]): this {
    const Xraw = this.extractMatrix(landmarks);
    const n = Xraw.length;
    const d = Xraw[0]?.length ?? FEATURE_DIM;
    this.classes = Array.from(new Set(labels)).sort();
    const k = this.classes.length;
    const classIndex = new Map(this.classes.map((c, idx) => [c, idx]));

    // StandardScaler
    this.mean = new Array(d).fill(0);
    for (const row of Xraw) {
      for (let j = 0; j < d; j++) this.mean[j] += row[j];
    }
    for (let j = 0; j < d; j++) this.mean[j] /= n;

    this.scale = new Array(d).fill(0);
    for (const row of Xraw) {
      for (let j = 0; j < d; j++) {
        const diff = row[j] - this.mean[j];
        this.scale[j] += diff * diff;
      }
    }
    for (let j = 0; j < d; j++) {
      const s = Math.sqrt(this.scale[j] / n);
      this.scale[j] = s > 1e-8 ? s : 1.0;
    }

    const X = Xraw.map((r) => this.standardizeRow(r));
    const yIdx = labels.map((l) => classIndex.get(l)!);

    // L2-regularized multinomial logistic regression via gradient descent
    this.weights = Array.from({ length: k }, () => new Array(d).fill(0));
    this.biases = new Array(k).fill(0);
    const reg = 1.0 / (this.cReg * n);
    const lr = 0.5;
    const epochs = 180;

    for (let ep = 0; ep < epochs; ep++) {
      const gradW = Array.from({ length: k }, () => new Array(d).fill(0));
      const gradB = new Array(k).fill(0);
      for (let i = 0; i < n; i++) {
        const xi = X[i];
        const probs = this.logitsToProbs(xi);
        const target = yIdx[i];
        for (let c = 0; c < k; c++) {
          const err = probs[c] - (c === target ? 1 : 0);
          gradB[c] += err;
          for (let j = 0; j < d; j++) {
            gradW[c][j] += err * xi[j];
          }
        }
      }
      for (let c = 0; c < k; c++) {
        this.biases[c] -= lr * (gradB[c] / n);
        for (let j = 0; j < d; j++) {
          this.weights[c][j] -= lr * (gradW[c][j] / n + reg * this.weights[c][j]);
        }
      }
    }
    return this;
  }

  private logitsToProbs(xScaled: number[]): number[] {
    const k = this.weights.length;
    const logits = new Array(k);
    let maxLogit = -Infinity;
    for (let c = 0; c < k; c++) {
      let s = this.biases[c];
      const wc = this.weights[c];
      for (let j = 0; j < wc.length; j++) {
        s += wc[j] * xScaled[j];
      }
      logits[c] = s;
      if (s > maxLogit) maxLogit = s;
    }
    let sumExp = 0;
    const probs = new Array(k);
    for (let c = 0; c < k; c++) {
      const e = Math.exp(logits[c] - maxLogit);
      probs[c] = e;
      sumExp += e;
    }
    for (let c = 0; c < k; c++) probs[c] /= sumExp;
    return probs;
  }

  predictProba(landmarks: HandLandmarks[]): number[][] {
    if (!this.classes) throw new Error("classifier is not fitted");
    return this.extractMatrix(landmarks).map((row) => this.logitsToProbs(this.standardizeRow(row)));
  }

  predictOne(lm: HandLandmarks): PredictionResult {
    try {
      const pr = this.predictProba([lm])[0];
      let bestIdx = 0;
      for (let i = 1; i < pr.length; i++) {
        if (pr[i] > pr[bestIdx]) bestIdx = i;
      }
      const best = this.classes![bestIdx];
      const conf = pr[bestIdx];
      return {
        label: conf >= this.threshold ? best : UNKNOWN,
        confidence: conf,
        bestLabel: best,
      };
    } catch {
      return { label: UNKNOWN, confidence: 0.0, bestLabel: null };
    }
  }

  predict(landmarks: HandLandmarks[]): string[] {
    return landmarks.map((l) => this.predictOne(l).label);
  }
}
