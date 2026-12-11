/** Real-time per-frame pipeline: landmarks -> classify -> smooth -> gloss buffer -> speech. */
import path from "node:path";
import { performance } from "node:perf_hooks";
import { StaticSignClassifier } from "./classifier.ts";
import { PredictionSmoother, DTWGestureClassifier } from "./temporal.ts";
import { Lexicon, GlossBuffer } from "./sentence.ts";
import { HANDSHAPES, SeededRng, makeSigner, renderHand, staticDataset, dynamicDataset } from "./synthetic.ts";
import { signerSplit } from "./governance.ts";
import type { HandLandmarks } from "./landmarks.ts";

export class NullSpeech {
  spoken: string[] = [];
  say(text: string): void {
    this.spoken.push(text);
  }
}

export interface FrameOutput {
  raw: string | null;
  confidence: number;
  emitted: string | null;
  accepted: boolean;
}

export class SignPipeline {
  clf: StaticSignClassifier;
  glosses: GlossBuffer;
  speech: NullSpeech | null;
  smoother: PredictionSmoother;
  latenciesMs: number[] = [];

  constructor(
    clf: StaticSignClassifier,
    glosses: GlossBuffer,
    speech: NullSpeech | null = null,
    smoother?: PredictionSmoother,
  ) {
    this.clf = clf;
    this.glosses = glosses;
    this.speech = speech;
    this.smoother = smoother ?? new PredictionSmoother(7, 5, clf.threshold, 5);
  }

  process(lm: HandLandmarks | null): FrameOutput {
    const t0 = performance.now();
    let raw: string | null = null;
    let conf = 0.0;
    if (lm !== null) {
      const pred = this.clf.predictOne(lm);
      raw = pred.label;
      conf = pred.confidence;
    }
    const { emitted } = this.smoother.update(raw, conf);
    let accepted = false;
    if (emitted !== null) {
      accepted = this.glosses.add(emitted);
      if (accepted && this.speech) {
        this.speech.say(this.glosses.lex.entries[emitted].text);
      }
    }
    this.latenciesMs.push(performance.now() - t0);
    return { raw, confidence: conf, emitted, accepted };
  }
}

export function runStreamDemo(rootDir: string, strict = false) {
  const { landmarks, labels } = staticDataset(10, 15, 11);
  const clf = new StaticSignClassifier().fit(landmarks, labels);
  const lex = Lexicon.fromJson(path.join(rootDir, "data", "lexicon_demo.json"));
  const sp = new NullSpeech();
  const gb = new GlossBuffer(lex, strict);
  const pipe = new SignPipeline(clf, gb, sp);
  const rng = new SeededRng(2026);
  const prof = makeSigner(rng, "UNSEEN_SIGNER");
  const plan: Array<[string | null, number]> = [
    ["HS_OPEN", 10],
    [null, 6],
    ["HS_FIST", 10],
    [null, 6],
    ["HS_PEACE", 10],
    [null, 6],
    ["HS_CLAW", 10],
  ];
  const log: string[] = [];
  for (const [lab, n] of plan) {
    for (let i = 0; i < n; i++) {
      const frame = lab === null ? null : renderHand(HANDSHAPES[lab], prof, rng);
      const r = pipe.process(frame);
      if (r.emitted) {
        log.push(`emitted ${r.emitted.padEnd(9)} accepted=${r.accepted ? "True" : "False"}`);
      }
    }
  }
  const sortedLat = [...pipe.latenciesMs].sort((a, b) => a - b);
  const meanMs = pipe.latenciesMs.reduce((a, b) => a + b, 0) / pipe.latenciesMs.length;
  const p95Ms = sortedLat[Math.floor(sortedLat.length * 0.95)] ?? meanMs;
  return {
    strict,
    plan: plan.map(([a, b]) => [a ?? "no-hand", b]),
    log,
    text: gb.text(),
    spoken: sp.spoken,
    skipped: gb.skipped,
    frames: plan.reduce((acc, [, n]) => acc + n, 0),
    pipeline_ms_mean: Number(meanMs.toFixed(4)),
    pipeline_ms_p95: Number(p95Ms.toFixed(4)),
  };
}

export function runStaticEval(seed = 0, jitterScale = 1.0) {
  const { landmarks, labels, signers } = staticDataset(12, 20, seed, jitterScale);
  const { trainIdx, testIdx } = signerSplit(signers, 0.34, seed);
  const trainL = trainIdx.map((i) => landmarks[i]);
  const trainY = trainIdx.map((i) => labels[i]);
  const testL = testIdx.map((i) => landmarks[i]);
  const testY = testIdx.map((i) => labels[i]);
  const clf = new StaticSignClassifier().fit(trainL, trainY);
  const preds = clf.predict(testL);
  let correct = 0;
  for (let i = 0; i < preds.length; i++) {
    if (preds[i] === testY[i]) correct++;
  }
  return {
    seed,
    jitterScale,
    nTrain: trainIdx.length,
    nTest: testIdx.length,
    accuracy: correct / testY.length,
  };
}

export function runDynamicEval(seed = 21) {
  const { sequences, labels, signers } = dynamicDataset(8, 5, seed);
  const { trainIdx, testIdx } = signerSplit(signers, 0.25, seed);
  const clf = new DTWGestureClassifier().fit(
    trainIdx.map((i) => sequences[i]),
    trainIdx.map((i) => labels[i]),
  );
  const testSeqs = testIdx.map((i) => sequences[i]);
  const testY = testIdx.map((i) => labels[i]);
  const t0 = performance.now();
  const preds = clf.predict(testSeqs);
  const msPerQuery = (performance.now() - t0) / testSeqs.length;
  let correct = 0;
  for (let i = 0; i < preds.length; i++) {
    if (preds[i] === testY[i]) correct++;
  }
  return {
    nTrain: trainIdx.length,
    nTest: testIdx.length,
    accuracy: correct / testY.length,
    msPerQuery: Number(msPerQuery.toFixed(3)),
  };
}
