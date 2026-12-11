/** Comprehensive evaluation suite: confusion matrix, precision/recall/F1, latency, noise sweep, stress, and multimodal ablation. */
import { performance } from "node:perf_hooks";
import { UNKNOWN } from "./classifier.ts";
import { handFeatures, type HandLandmarks } from "./landmarks.ts";
import { signerSplit } from "./governance.ts";
import { createModel, type BaseSignModel, type ModelArchitecture } from "./models.ts";
import {
  correctedForHandedness,
  dropout,
  handednessFlip,
  jump,
  occludeTips,
} from "./robust.ts";
import { HANDSHAPES, SeededRng, makeSigner, renderHand, staticDataset } from "./synthetic.ts";
import { faceFeatures, renderFace, twoHandFeatures } from "./multimodal.ts";
import { StaticSignClassifier } from "./classifier.ts";

export interface ClassMetric {
  label: string;
  support: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface EvaluationReport {
  architecture: string;
  provenance: {
    source: "synthetic" | "user_dataset";
    seed: number;
    jitterScale: number;
    nTrain: number;
    nTest: number;
    trainSigners: number;
    testSigners: number;
    timestamp: string;
  };
  accuracy: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  unknownRejectionRate: number;
  accuracyOnAccepted: number;
  falseRejectionRate: number;
  meanLatencyMs: number;
  p95LatencyMs: number;
  throughputFps: number;
  labels: string[];
  confusion: number[][];
  perClass: ClassMetric[];
}

export function evaluateModel(
  model: BaseSignModel,
  testLandmarks: HandLandmarks[],
  testLabels: string[],
  meta: EvaluationReport["provenance"],
): EvaluationReport {
  const classLabels = Array.from(new Set(testLabels)).sort();
  const colLabels = [...classLabels, UNKNOWN];
  const rowMap = new Map(classLabels.map((l, i) => [l, i]));
  const colMap = new Map(colLabels.map((l, i) => [l, i]));
  const confusion = Array.from({ length: classLabels.length }, () => new Array(colLabels.length).fill(0));

  const latencies: number[] = [];
  const preds: string[] = [];
  for (let i = 0; i < testLandmarks.length; i++) {
    const t0 = performance.now();
    const res = model.predictOne(testLandmarks[i]);
    latencies.push(performance.now() - t0);
    preds.push(res.label);
    const r = rowMap.get(testLabels[i]);
    const c = colMap.get(res.label) ?? colMap.get(UNKNOWN)!;
    if (r !== undefined) confusion[r][c] += 1;
  }

  let correct = 0;
  let accepted = 0;
  let acceptedCorrect = 0;
  let rejected = 0;
  for (let i = 0; i < preds.length; i++) {
    if (preds[i] === testLabels[i]) correct++;
    if (preds[i] === UNKNOWN) {
      rejected++;
    } else {
      accepted++;
      if (preds[i] === testLabels[i]) acceptedCorrect++;
    }
  }

  const perClass: ClassMetric[] = classLabels.map((label, rIdx) => {
    const tp = confusion[rIdx][rIdx];
    const support = confusion[rIdx].reduce((a, b) => a + b, 0);
    let predCount = 0;
    for (let r = 0; r < classLabels.length; r++) predCount += confusion[r][rIdx];
    const precision = predCount > 0 ? tp / predCount : 0;
    const recall = support > 0 ? tp / support : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return { label, support, precision, recall, f1 };
  });

  const sortedLat = [...latencies].sort((a, b) => a - b);
  const meanLatencyMs = latencies.reduce((a, b) => a + b, 0) / Math.max(1, latencies.length);
  const p95LatencyMs = sortedLat[Math.floor(sortedLat.length * 0.95)] ?? meanLatencyMs;

  return {
    architecture: model.architecture,
    provenance: meta,
    accuracy: correct / Math.max(1, testLabels.length),
    macroPrecision: perClass.reduce((a, c) => a + c.precision, 0) / Math.max(1, perClass.length),
    macroRecall: perClass.reduce((a, c) => a + c.recall, 0) / Math.max(1, perClass.length),
    macroF1: perClass.reduce((a, c) => a + c.f1, 0) / Math.max(1, perClass.length),
    unknownRejectionRate: rejected / Math.max(1, testLabels.length),
    accuracyOnAccepted: accepted > 0 ? acceptedCorrect / accepted : 0,
    falseRejectionRate: rejected / Math.max(1, testLabels.length),
    meanLatencyMs: Number(meanLatencyMs.toFixed(4)),
    p95LatencyMs: Number(p95LatencyMs.toFixed(4)),
    throughputFps: meanLatencyMs > 0 ? Math.round(1000 / meanLatencyMs) : 0,
    labels: colLabels,
    confusion,
    perClass,
  };
}

export function runArchitectureEval(opts: {
  architecture?: ModelArchitecture;
  seed?: number;
  jitterScale?: number;
  threshold?: number;
  testFraction?: number;
}): { model: BaseSignModel; report: EvaluationReport } {
  const architecture = opts.architecture ?? "logistic";
  const seed = opts.seed ?? 0;
  const jitterScale = opts.jitterScale ?? 1.0;
  const threshold = opts.threshold ?? 0.6;
  const testFraction = opts.testFraction ?? 0.34;

  const { landmarks, labels, signers } = staticDataset(12, 16, seed, jitterScale);
  const { trainIdx, testIdx } = signerSplit(signers, testFraction, seed);
  const trainSigners = new Set(trainIdx.map((i) => signers[i])).size;
  const testSigners = new Set(testIdx.map((i) => signers[i])).size;

  const model = createModel(architecture, threshold).fit(
    trainIdx.map((i) => landmarks[i]),
    trainIdx.map((i) => labels[i]),
  );

  const report = evaluateModel(
    model,
    testIdx.map((i) => landmarks[i]),
    testIdx.map((i) => labels[i]),
    {
      source: "synthetic",
      seed,
      jitterScale,
      nTrain: trainIdx.length,
      nTest: testIdx.length,
      trainSigners,
      testSigners,
      timestamp: new Date().toISOString(),
    },
  );
  return { model, report };
}

export function runNoiseSweepEval(architecture: ModelArchitecture = "logistic", seed = 0) {
  const levels = [0.5, 1, 2, 4, 6, 8];
  return levels.map((jitterScale) => {
    const { report } = runArchitectureEval({ architecture, seed, jitterScale });
    return {
      jitterScale,
      landmarkNoiseSd: Number((0.008 * jitterScale).toFixed(4)),
      accuracy: report.accuracy,
      macroF1: report.macroF1,
      unknownRate: report.unknownRejectionRate,
    };
  });
}

export function runStressBenchmark(seed = 0) {
  const { landmarks, labels, signers } = staticDataset(10, 12, seed);
  const { trainIdx, testIdx } = signerSplit(signers, 0.34, seed);
  const base = createModel("logistic", 0.6).fit(
    trainIdx.map((i) => landmarks[i]),
    trainIdx.map((i) => labels[i]),
  );
  const robust = createModel("robust", 0.6).fit(
    trainIdx.map((i) => landmarks[i]),
    trainIdx.map((i) => labels[i]),
  );
  const testL = testIdx.map((i) => landmarks[i]);
  const testY = testIdx.map((i) => labels[i]);
  const rng = new SeededRng(100 + seed);

  const conditions = [
    { name: "clean", xs: testL },
    { name: "dropout", xs: testL.map((l) => dropout(l, rng, 4)) },
    { name: "jump", xs: testL.map((l) => jump(l, rng, 2, 0.5)) },
    { name: "occlusion", xs: testL.map((l) => occludeTips(l, rng, 2)) },
    { name: "flip_unlabeled", xs: testL.map((l) => handednessFlip(l)) },
    { name: "flip_with_handedness", xs: testL.map((l) => correctedForHandedness(handednessFlip(l), "Left")) },
  ];

  return conditions.map((c) => {
    const basePred = base.predict(c.xs);
    const robPred = robust.predict(c.xs);
    const baseAcc = basePred.filter((p, i) => p === testY[i]).length / testY.length;
    const robAcc = robPred.filter((p, i) => p === testY[i]).length / testY.length;
    return {
      condition: c.name,
      baseline: Number(baseAcc.toFixed(4)),
      robust: Number(robAcc.toFixed(4)),
    };
  });
}

export function runMultimodalAblation(seed = 0) {
  const rng = new SeededRng(seed + 5);
  const shapes = ["HS_OPEN", "HS_POINT", "HS_FIST"] as const;
  const exprs = ["neutral", "question", "negation"] as const;
  const xm: number[][] = [];
  const xmf: number[][] = [];
  const y: string[] = [];
  const g: string[] = [];

  for (let s = 0; s < 10; s++) {
    const prof = makeSigner(rng, `N${String(s).padStart(2, "0")}`);
    for (const hs of shapes) {
      for (const ex of exprs) {
        for (let k = 0; k < 8; k++) {
          const h = renderHand(HANDSHAPES[hs], prof, rng, [rng.uniform(0.5, 0.7), rng.uniform(0.45, 0.65)]);
          const hf = handFeatures(h, true);
          const ff = faceFeatures(renderFace(ex, rng, rng.normal(0, 0.04)));
          xm.push(hf);
          xmf.push([...hf, ...ff]);
          y.push(`${hs}|${ex}`);
          g.push(prof.signerId);
        }
      }
    }
  }
  const { trainIdx, testIdx } = signerSplit(g, 0.3, seed);
  // Measure linear separability via nearest-centroid on feature vectors (synthetic fixture check)
  const evalVectors = (X: number[][]) => {
    const classes = Array.from(new Set(y)).sort();
    const centroids = classes.map((cls) => {
      const rows = trainIdx.filter((i) => y[i] === cls).map((i) => X[i]);
      const dim = rows[0].length;
      const mean = new Array(dim).fill(0);
      for (const r of rows) for (let j = 0; j < dim; j++) mean[j] += r[j] / rows.length;
      return { cls, mean };
    });
    let ok = 0;
    for (const idx of testIdx) {
      let bestCls = "";
      let bestDist = Infinity;
      for (const c of centroids) {
        let d = 0;
        for (let j = 0; j < c.mean.length; j++) {
          const diff = X[idx][j] - c.mean[j];
          d += diff * diff;
        }
        if (d < bestDist) {
          bestDist = d;
          bestCls = c.cls;
        }
      }
      if (bestCls === y[idx]) ok++;
    }
    return Number((ok / testIdx.length).toFixed(4));
  };

  // Two-hand fixture check
  const xr: HandLandmarks[] = [];
  const x2h: number[][] = [];
  const y2: string[] = [];
  const g2: string[] = [];
  for (let s = 0; s < 10; s++) {
    const prof = makeSigner(rng, `T${String(s).padStart(2, "0")}`);
    for (const a of shapes) {
      for (const b of shapes) {
        for (let k = 0; k < 6; k++) {
          const l = renderHand(HANDSHAPES[a], prof, rng, [rng.uniform(0.25, 0.4), rng.uniform(0.5, 0.7)]);
          const r = renderHand(HANDSHAPES[b], prof, rng, [rng.uniform(0.6, 0.75), rng.uniform(0.5, 0.7)]);
          xr.push(r);
          x2h.push(twoHandFeatures(l, r));
          y2.push(`${a}+${b}`);
          g2.push(prof.signerId);
        }
      }
    }
  }
  const split2 = signerSplit(g2, 0.3, seed);
  const clfRight = new StaticSignClassifier(0.0).fit(
    split2.trainIdx.map((i) => xr[i]),
    split2.trainIdx.map((i) => y2[i]),
  );
  const rightPred = clfRight.predict(split2.testIdx.map((i) => xr[i]));
  const rightOnlyAcc = rightPred.filter((p, i) => p === y2[split2.testIdx[i]]).length / split2.testIdx.length;

  const classes2 = Array.from(new Set(y2)).sort();
  const cents2 = classes2.map((cls) => {
    const rows = split2.trainIdx.filter((i) => y2[i] === cls).map((i) => x2h[i]);
    const dim = rows[0].length;
    const mean = new Array(dim).fill(0);
    for (const r of rows) for (let j = 0; j < dim; j++) mean[j] += r[j] / rows.length;
    return { cls, mean };
  });
  let twoHandOk = 0;
  for (const idx of split2.testIdx) {
    let bestCls = "";
    let bestDist = Infinity;
    for (const c of cents2) {
      let d = 0;
      for (let j = 0; j < c.mean.length; j++) {
        const diff = x2h[idx][j] - c.mean[j];
        d += diff * diff;
      }
      if (d < bestDist) {
        bestDist = d;
        bestCls = c.cls;
      }
    }
    if (bestCls === y2[idx]) twoHandOk++;
  }

  return {
    nonmanual: {
      manualOnly: evalVectors(xm),
      manualPlusFace: evalVectors(xmf),
      chance: Number((1 / 9).toFixed(4)),
    },
    twoHand: {
      rightOnly: Number(rightOnlyAcc.toFixed(4)),
      bothHands: Number((twoHandOk / split2.testIdx.length).toFixed(4)),
      chance: Number((1 / 9).toFixed(4)),
    },
  };
}
