import assert from "node:assert/strict";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
  FEATURE_DIM,
  TemporalLandmarkStabilizer,
  assessLandmarkQuality,
  curlProxy,
  handFeatures,
  handPositionAndOrientation,
  normalizeHand,
  validateLandmarks,
} from "../src/signbridge/landmarks.ts";
import {
  HANDSHAPES,
  SeededRng,
  dynamicDataset,
  makeSigner,
  renderHand,
  staticDataset,
} from "../src/signbridge/synthetic.ts";
import { StaticSignClassifier, UNKNOWN } from "../src/signbridge/classifier.ts";
import { DTWGestureClassifier, PredictionSmoother, dtwDistance, resample } from "../src/signbridge/temporal.ts";
import { GlossBuffer, Lexicon } from "../src/signbridge/sentence.ts";
import { DatasetManifest, signerSplit } from "../src/signbridge/governance.ts";
import { PoseImputer, RobustStaticClassifier, correctedForHandedness, dropout, handednessFlip } from "../src/signbridge/robust.ts";
import { runStreamDemo } from "../src/signbridge/pipeline.ts";
import {
  FACE_DIM,
  POSE_DIM,
  TWO_HAND_DIM,
  faceFeatures,
  multimodalFuse,
  poseFeatures,
  renderFace,
  renderPose,
  twoHandFeatures,
} from "../src/signbridge/multimodal.ts";
import {
  KNNClassifier,
  MLPSignClassifier,
  ModelRegistry,
  NearestCentroidClassifier,
} from "../src/signbridge/models.ts";
import {
  runArchitectureEval,
  runMultimodalAblation,
  runStressBenchmark,
} from "../src/signbridge/evaluation.ts";
import { DatasetManager } from "../src/signbridge/dataset.ts";
import { createApp } from "../server.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");

test("landmarks: translation/scale invariance and curl proxy", () => {
  const rng = new SeededRng(42);
  const prof = makeSigner(rng, "T0");
  const open = renderHand(HANDSHAPES.HS_OPEN, prof, rng, [0.4, 0.5]);
  const shifted = open.map(([x, y, z]) => [x * 2 + 0.3, y * 2 - 0.2, z * 2] as [number, number, number]);
  const f1 = handFeatures(open);
  const f2 = handFeatures(shifted);
  assert.equal(f1.length, FEATURE_DIM);
  for (let i = 0; i < f1.length; i++) {
    assert.ok(Math.abs(f1[i] - f2[i]) < 1e-6);
  }
  const fist = renderHand(HANDSHAPES.HS_FIST, prof, rng);
  const cOpen = curlProxy(open).reduce((a, b) => a + b, 0);
  const cFist = curlProxy(fist).reduce((a, b) => a + b, 0);
  assert.ok(cFist > cOpen);
  assert.throws(() => validateLandmarks([[0, 0, 0]]));
  const deg = Array.from({ length: 21 }, () => [0.5, 0.5, 0.0] as [number, number, number]);
  assert.throws(() => normalizeHand(deg));
});

test("static classifier: signer-independent accuracy and degenerate rejection", () => {
  const { landmarks, labels, signers } = staticDataset(12, 20, 0);
  const { trainIdx, testIdx } = signerSplit(signers, 0.34, 0);
  const clf = new StaticSignClassifier().fit(
    trainIdx.map((i) => landmarks[i]),
    trainIdx.map((i) => labels[i]),
  );
  const preds = clf.predict(testIdx.map((i) => landmarks[i]));
  const acc = preds.filter((p, idx) => p === labels[testIdx[idx]]).length / testIdx.length;
  assert.ok(acc > 0.95, `expected >95% static accuracy, got ${acc}`);
  const deg = Array.from({ length: 21 }, () => [0.1, 0.1, 0.1] as [number, number, number]);
  assert.equal(clf.predictOne(deg).label, UNKNOWN);
});

test("temporal: DTW identity, resampling, smoother, and dynamic signer-independent", () => {
  const seqA = [
    [0, 0],
    [1, 1],
    [2, 2],
  ];
  assert.equal(dtwDistance(seqA, seqA), 0);
  assert.equal(resample(seqA, 5).length, 5);

  const sm = new PredictionSmoother(7, 5, 0.6, 5);
  let emittedCount = 0;
  for (let i = 0; i < 8; i++) {
    if (sm.update("HS_OPEN", 0.9).emitted) emittedCount++;
  }
  assert.equal(emittedCount, 1);

  const { sequences, labels, signers } = dynamicDataset(8, 5, 21);
  const { trainIdx, testIdx } = signerSplit(signers, 0.25, 21);
  const dtw = new DTWGestureClassifier().fit(
    trainIdx.map((i) => sequences[i]),
    trainIdx.map((i) => labels[i]),
  );
  const preds = dtw.predict(testIdx.map((i) => sequences[i]));
  const acc = preds.filter((p, idx) => p === labels[testIdx[idx]]).length / testIdx.length;
  assert.ok(acc >= 0.95, `expected >=95% dynamic accuracy, got ${acc}`);
});

test("governance & sentence lexicon strict vs lenient gating", () => {
  const manifest = new DatasetManifest([
    {
      sample_id: "s1",
      signer_id: "u1",
      label: "HS_OPEN",
      consent_id: "c1",
      consent_given: true,
      license: "CC-BY-4.0",
      validation_status: "validated",
      validated_by: "deaf_validator_1",
    },
    {
      sample_id: "s2",
      signer_id: "u2",
      label: "HS_FIST",
      consent_id: null,
      consent_given: false,
      license: "CC-BY-4.0",
      validation_status: "validated",
      validated_by: null,
    },
  ]);
  assert.ok(manifest.validate().length >= 2);
  assert.equal(manifest.trainable().length, 1);

  const lex = Lexicon.fromJson(path.join(ROOT_DIR, "data", "lexicon_demo.json"));
  const strictBuf = new GlossBuffer(lex, true);
  assert.equal(strictBuf.add("HS_OPEN"), false);
  const lenientBuf = new GlossBuffer(lex, false);
  assert.equal(lenientBuf.add("HS_OPEN"), true);
  assert.equal(lenientBuf.text(), "[open palm]*");
});

test("robust imputer repairs dropout and end-to-end stream runs", () => {
  const { landmarks, labels, signers } = staticDataset(8, 12, 3);
  const { trainIdx, testIdx } = signerSplit(signers, 0.3, 3);
  const rob = new RobustStaticClassifier().fit(
    trainIdx.map((i) => landmarks[i]),
    trainIdx.map((i) => labels[i]),
  );
  const rng = new SeededRng(99);
  const sample = landmarks[testIdx[0]];
  const dropped = dropout(sample, rng, 4);
  const imp = new PoseImputer().fit(trainIdx.map((i) => landmarks[i]));
  const { repaired, replacedCount } = imp.repair(dropped);
  assert.ok(repaired !== null && replacedCount >= 4);
  assert.equal(rob.predictOne(dropped).label, labels[testIdx[0]]);

  const flipped = handednessFlip(sample);
  const restored = correctedForHandedness(flipped, "Left");
  for (let i = 0; i < 21; i++) {
    assert.ok(Math.abs(restored[i][0] - sample[i][0]) < 1e-9);
  }

  const stream = runStreamDemo(ROOT_DIR, false);
  assert.equal(stream.text, "[open palm]* [closed fist]* [two fingers]*");
  assert.deepEqual(stream.skipped, ["HS_CLAW"]);
});

test("landmarks quality assessment, orientation, and EMA stabilizer", () => {
  const rng = new SeededRng(12);
  const prof = makeSigner(rng, "Q0");
  const clean = renderHand(HANDSHAPES.HS_PEACE, prof, rng, [0.5, 0.55]);
  const qGood = assessLandmarkQuality(clean);
  assert.equal(qGood.valid, true);
  assert.equal(qGood.finiteRatio, 1);
  assert.ok(qGood.scale > 0.01);

  const degraded = clean.map((p, idx) => (idx === 8 ? [NaN, 0, 0] : p)) as [number, number, number][];
  const qBad = assessLandmarkQuality(degraded);
  assert.equal(qBad.valid, false);
  assert.ok(qBad.finiteRatio < 1);

  const orient = handPositionAndOrientation(clean);
  assert.equal(orient.wrist.length, 3);
  assert.ok(Number.isFinite(orient.inPlaneAngleDeg));

  const stab = new TemporalLandmarkStabilizer(0.5);
  const s1 = stab.update(clean);
  const shifted = clean.map(([x, y, z]) => [x + 0.1, y, z] as [number, number, number]);
  const s2 = stab.update(shifted)!;
  assert.ok(Math.abs(s2[0][0] - (clean[0][0] + 0.05)) < 1e-9);
  assert.ok(s1 !== null);
  assert.equal(stab.update(null), null);
});

test("multimodal feature extractors and fusion", () => {
  const rng = new SeededRng(33);
  const prof = makeSigner(rng, "MM0");
  const left = renderHand(HANDSHAPES.HS_OPEN, prof, rng, [0.3, 0.6]);
  const right = renderHand(HANDSHAPES.HS_FIST, prof, rng, [0.7, 0.6]);
  const faceNeutral = renderFace("neutral", rng);
  const faceQuestion = renderFace("question", rng);
  const pose = renderPose([0.7, 0.55], rng, "right");

  const fN = faceFeatures(faceNeutral);
  const fQ = faceFeatures(faceQuestion);
  assert.equal(fN.length, FACE_DIM);
  assert.ok(fQ[2] > fN[2], "question expression should elevate eyebrow-eye distance");

  const pVec = poseFeatures(pose);
  assert.equal(pVec.length, POSE_DIM);

  const thVec = twoHandFeatures(left, right);
  assert.equal(thVec.length, TWO_HAND_DIM);

  const fused = multimodalFuse({ left, right, face: faceQuestion, pose });
  assert.equal(fused.vector.length, TWO_HAND_DIM + FACE_DIM + POSE_DIM);
  assert.deepEqual(fused.modalitiesActive, ["left_hand", "right_hand", "face", "pose"]);
});

test("models: MLP, KNN, NearestCentroid & ModelRegistry lifecycle", () => {
  const { landmarks, labels, signers } = staticDataset(9, 12, 7);
  const { trainIdx, testIdx } = signerSplit(signers, 0.34, 7);
  const trX = trainIdx.map((i) => landmarks[i]);
  const trY = trainIdx.map((i) => labels[i]);
  const teX = testIdx.map((i) => landmarks[i]);
  const teY = testIdx.map((i) => labels[i]);

  for (const model of [
    new MLPSignClassifier([32, 16], 0.55, 1),
    new KNNClassifier(3, 0.55),
    new NearestCentroidClassifier(0.45),
  ]) {
    model.fit(trX, trY);
    const preds = model.predict(teX);
    const acc = preds.filter((p, i) => p === teY[i]).length / teY.length;
    assert.ok(acc > 0.9, `${model.architecture} expected >90% synthetic accuracy, got ${acc}`);
  }

  const reg = new ModelRegistry();
  assert.ok(reg.list().length >= 3);
  const initialActive = reg.activeId;
  const second = reg.list().find((m) => m.id !== initialActive)!;
  assert.equal(reg.setActive(second.id), true);
  assert.equal(reg.activeId, second.id);
  assert.equal(reg.delete(second.id), true);
  assert.notEqual(reg.activeId, second.id);
});

test("evaluation suite: architecture eval, stress benchmark, and multimodal ablation", () => {
  const { report } = runArchitectureEval({ architecture: "knn", seed: 2 });
  assert.ok(report.accuracy > 0.9);
  assert.equal(report.provenance.source, "synthetic");
  assert.ok(report.confusion.length >= 9);

  const stress = runStressBenchmark(0);
  const flipRow = stress.find((r) => r.condition === "flip_unlabeled")!;
  const correctedRow = stress.find((r) => r.condition === "flip_with_handedness")!;
  assert.ok(correctedRow.baseline > flipRow.baseline);

  const ablation = runMultimodalAblation(0);
  assert.ok(ablation.nonmanual.manualPlusFace > ablation.nonmanual.manualOnly);
  assert.ok(ablation.twoHand.bothHands > ablation.twoHand.rightOnly);
});

test("dataset manager: governance gates, ISL placeholder block, review, and deletion", () => {
  const dm = new DatasetManager();
  const blocked = dm.ingestRecords([
    {
      sample_id: "BAD-ISL-1",
      signer_id: "U10",
      label: "HS_OPEN",
      consent_id: "C10",
      consent_given: true,
      license: "CC-BY-4.0",
      language_code: "ISL",
    },
  ]);
  assert.equal(blocked.added, 0);
  assert.ok(blocked.errors[0].includes("HS_OPEN"));

  const added = dm.ingestRecords([
    {
      sample_id: "ISL-NEW-202",
      signer_id: "U11",
      label: "THANK_YOU_ISL",
      consent_id: "C11",
      consent_given: true,
      license: "CC-BY-4.0",
      language_code: "ISL",
      validation_status: "pending",
    },
  ]);
  assert.equal(added.added, 1);
  const reviewed = dm.reviewSample("ISL-NEW-202", "validated", "DEAF_CONSULTANT_01", "Mumbai");
  assert.ok(reviewed && reviewed.validation_status === "validated");
  assert.equal(dm.deleteSample("ISL-NEW-202"), true);
  assert.ok(dm.getAuditLog().some((e) => e.action === "DELETE_SAMPLE" && e.sampleId === "ISL-NEW-202"));
});

test("API integration: health, train, predict, sequence, evaluate, datasets, lexicon", async () => {
  const app = createApp();
  const server = app.listen(0);
  await new Promise<void>((resolve) => server.once("listening", resolve));
  const addr = server.address();
  const port = typeof addr === "object" && addr ? addr.port : 0;
  const base = `http://127.0.0.1:${port}`;

  try {
    const health = await fetch(`${base}/api/health`).then((r) => r.json());
    assert.equal(health.ok, true);
    assert.ok(health.modelCount >= 3);

    const trainRes = await fetch(`${base}/api/train`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ architecture: "knn", seed: 1, name: "Test KNN" }),
    }).then((r) => r.json());
    assert.equal(trainRes.model.architecture, "knn");
    assert.ok(trainRes.evaluation.accuracy > 0.9);

    const rng = new SeededRng(5);
    const prof = makeSigner(rng, "API_TEST");
    const lm = renderHand(HANDSHAPES.HS_FIST, prof, rng);

    const predRes = await fetch(`${base}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ landmarks: lm }),
    }).then((r) => r.json());
    assert.equal(predRes.label, "HS_FIST");

    const badPred = await fetch(`${base}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ landmarks: [[0, 0, 0]] }),
    });
    assert.equal(badPred.status, 400);

    const dyn = dynamicDataset(1, 1, 21);
    const seqRes = await fetch(`${base}/api/predict/sequence`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sequence: dyn.sequences[0] }),
    }).then((r) => r.json());
    assert.equal(seqRes.label, dyn.labels[0]);

    const evalRes = await fetch(`${base}/api/evaluate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ architecture: "centroid", seed: 0 }),
    }).then((r) => r.json());
    assert.ok(evalRes.static.accuracy > 0.85);
    assert.ok(evalRes.dynamic.accuracy >= 0.9);

    const lexRes = await fetch(`${base}/api/lexicon`).then((r) => r.json());
    assert.ok(Array.isArray(lexRes.entries) && lexRes.entries.length > 0);
  } finally {
    await new Promise<void>((resolve, reject) => server.close((e) => (e ? reject(e) : resolve())));
  }
});

