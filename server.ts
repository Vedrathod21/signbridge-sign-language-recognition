import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { performance } from "node:perf_hooks";
import express from "express";
import {
  assessLandmarkQuality,
  handFeatures,
  handPositionAndOrientation,
  type HandLandmarks,
} from "./src/signbridge/landmarks.ts";
import {
  binaryHandshapes,
  dynamicDataset,
  HANDSHAPES,
  makeSigner,
  renderHand,
  SeededRng,
  staticDataset,
} from "./src/signbridge/synthetic.ts";
import { DTWGestureClassifier, PredictionSmoother } from "./src/signbridge/temporal.ts";
import { GlossBuffer } from "./src/signbridge/sentence.ts";
import { signerSplit } from "./src/signbridge/governance.ts";
import {
  correctedForHandedness,
  dropout,
  handednessFlip,
  jump,
  occludeTips,
  PoseImputer,
} from "./src/signbridge/robust.ts";
import {
  ModelRegistry,
  type ModelArchitecture,
} from "./src/signbridge/models.ts";
import {
  runArchitectureEval,
  runMultimodalAblation,
  runNoiseSweepEval,
  runStressBenchmark,
} from "./src/signbridge/evaluation.ts";
import { DatasetManager, LexiconManager } from "./src/signbridge/dataset.ts";
import {
  parseLandmarksStrict,
  sanitizePlainObject,
  sanitizeString,
  SlidingWindowRateLimiter,
} from "./src/signbridge/security.ts";
import { runDynamicEval } from "./src/signbridge/pipeline.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = __dirname;
const PORT = Number(process.env.PORT) || 3000;

export function createApp() {
  const app = express();
  app.set("trust proxy", true);
  app.use(express.json({ limit: "2mb" }));

  const registry = new ModelRegistry();
  const datasetManager = new DatasetManager();
  const lexiconManager = new LexiconManager(ROOT_DIR);
  const computeLimiter = new SlidingWindowRateLimiter(45, 60_000);

  // Lazy-fitted DTW model & PoseImputer for sequence and playground endpoints
  const dynData = dynamicDataset(8, 5, 21);
  const dynSplit = signerSplit(dynData.signers, 0.25, 21);
  const dtwModel = new DTWGestureClassifier(0.5, 1.5, 20).fit(
    dynSplit.trainIdx.map((i) => dynData.sequences[i]),
    dynSplit.trainIdx.map((i) => dynData.labels[i]),
  );
  const imputerBase = staticDataset(10, 12, 11);
  const sharedImputer = new PoseImputer().fit(imputerBase.landmarks);

  app.get("/api/health", (_req, res) => {
    const active = registry.getActive();
    res.json({
      ok: true,
      runtime: "node",
      port: PORT,
      activeModelId: active.id,
      activeModelName: active.name,
      modelCount: registry.list().length,
    });
  });

  app.get("/api/results", (_req, res) => {
    const filePath = path.join(ROOT_DIR, "demo", "results.json");
    res.json(JSON.parse(fs.readFileSync(filePath, "utf-8")));
  });

  app.get("/api/v2", (_req, res) => {
    const filePath = path.join(ROOT_DIR, "demo", "v2_results.json");
    res.json(JSON.parse(fs.readFileSync(filePath, "utf-8")));
  });

  app.get("/api/models", (_req, res) => {
    res.json({
      activeId: registry.activeId,
      models: registry.list(),
    });
  });

  app.post("/api/models/activate", (req, res) => {
    const body = sanitizePlainObject(req.body);
    const id = sanitizeString(body.id, 80);
    if (!id || !registry.setActive(id)) {
      res.status(404).json({ error: "Model not found" });
      return;
    }
    res.json({ activeId: registry.activeId, models: registry.list() });
  });

  app.delete("/api/models/:id", (req, res) => {
    const id = sanitizeString(req.params.id, 80);
    if (!registry.delete(id)) {
      res.status(400).json({ error: "Cannot delete missing or sole remaining model" });
      return;
    }
    res.json({ activeId: registry.activeId, models: registry.list() });
  });

  app.post("/api/train", computeLimiter.middleware, (req, res) => {
    const body = sanitizePlainObject(req.body);
    const archRaw = sanitizeString(body.architecture, 20) || "logistic";
    const allowedArch = new Set<ModelArchitecture>(["logistic", "mlp", "knn", "centroid", "robust"]);
    const architecture: ModelArchitecture = allowedArch.has(archRaw as ModelArchitecture)
      ? (archRaw as ModelArchitecture)
      : "logistic";

    const seed = Number.isFinite(Number(body.seed)) ? Math.max(0, Math.min(9999, Math.trunc(Number(body.seed)))) : 0;
    const jitterScale = Number.isFinite(Number(body.jitterScale))
      ? Math.max(0.2, Math.min(10, Number(body.jitterScale)))
      : 1.0;
    const threshold = Number.isFinite(Number(body.threshold))
      ? Math.max(0.1, Math.min(0.99, Number(body.threshold)))
      : 0.6;
    const testFraction = Number.isFinite(Number(body.testFraction))
      ? Math.max(0.15, Math.min(0.5, Number(body.testFraction)))
      : 0.34;

    const t0 = performance.now();
    const { model, report } = runArchitectureEval({
      architecture,
      seed,
      jitterScale,
      threshold,
      testFraction,
    });
    const trainTotalMs = Number((performance.now() - t0).toFixed(2));

    const customName = sanitizeString(body.name, 80);
    const id = `sb-${architecture}-s${seed}-${Date.now().toString(36)}`;
    const record = {
      id,
      name: customName || `${architecture.toUpperCase()} Run (seed ${seed})`,
      architecture,
      version: "0.2.0",
      languageCode: "SYNTHETIC_PLACEHOLDER",
      isSynthetic: true,
      datasetProvenance: `synthetic_kinematic_seed_${seed}_jitter_${jitterScale}`,
      accuracy: report.accuracy,
      macroF1: report.macroF1,
      meanLatencyMs: report.meanLatencyMs,
      trainSamples: report.provenance.nTrain,
      testSamples: report.provenance.nTest,
      createdAt: new Date().toISOString(),
      classes: model.classes ?? [],
      model,
    };
    registry.register(record);
    if (body.activate !== false) {
      registry.setActive(id);
    }

    res.json({
      trainTotalMs,
      model: {
        ...record,
        model: undefined,
        active: registry.activeId === id,
      },
      evaluation: report,
    });
  });

  app.post("/api/predict", (req, res) => {
    const body = sanitizePlainObject(req.body);
    let landmarks: HandLandmarks;
    try {
      landmarks = parseLandmarksStrict(body.landmarks);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : "Invalid landmarks" });
      return;
    }

    const modelId = sanitizeString(body.modelId, 80);
    const entry = (modelId ? registry.get(modelId) : undefined) ?? registry.getActive();
    const thresholdOverride = Number(body.threshold);
    const prevThreshold = entry.model.threshold;
    if (Number.isFinite(thresholdOverride) && thresholdOverride >= 0.05 && thresholdOverride <= 0.99) {
      entry.model.threshold = thresholdOverride;
    }

    const t0 = performance.now();
    const quality = assessLandmarkQuality(landmarks);
    const pred = entry.model.predictOne(landmarks);
    const probs = pred.bestLabel ? entry.model.predictProba([landmarks])[0] : [];
    const orientation = handPositionAndOrientation(landmarks);
    const latencyMs = Number((performance.now() - t0).toFixed(4));
    entry.model.threshold = prevThreshold;

    res.json({
      modelId: entry.id,
      modelName: entry.name,
      isSynthetic: entry.isSynthetic,
      ...pred,
      classes: entry.model.classes ?? [],
      probabilities: probs,
      quality,
      orientation,
      latencyMs,
    });
  });

  app.post("/api/predict/sequence", (req, res) => {
    const body = sanitizePlainObject(req.body);
    const seqRaw = body.sequence;
    if (!Array.isArray(seqRaw) || seqRaw.length < 3 || seqRaw.length > 240) {
      res.status(400).json({ error: "Sequence must contain between 3 and 240 frames" });
      return;
    }
    let seq: HandLandmarks[];
    try {
      seq = seqRaw.map((frame) => parseLandmarksStrict(frame));
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : "Invalid sequence frame" });
      return;
    }
    const t0 = performance.now();
    const pred = dtwModel.predictOne(seq);
    const latencyMs = Number((performance.now() - t0).toFixed(3));
    res.json({ ...pred, frames: seq.length, latencyMs });
  });

  app.post("/api/stream", (req, res) => {
    const body = sanitizePlainObject(req.body);
    const strict = Boolean(body.strict);
    const modelId = sanitizeString(body.modelId, 80);
    const entry = (modelId ? registry.get(modelId) : undefined) ?? registry.getActive();
    const minConf = Number.isFinite(Number(body.threshold)) ? Number(body.threshold) : entry.model.threshold;
    const windowSize = Number.isFinite(Number(body.window)) ? Math.max(3, Math.min(15, Number(body.window))) : 7;
    const minVotes = Number.isFinite(Number(body.minVotes)) ? Math.max(2, Math.min(windowSize, Number(body.minVotes))) : 5;

    const smoother = new PredictionSmoother(windowSize, minVotes, minConf, 5);
    const gb = new GlossBuffer(lexiconManager.lexicon, strict);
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
    const latencies: number[] = [];
    const framesTimeline: Array<{ frame: number; expected: string; raw: string | null; confidence: number; emitted: string | null; accepted: boolean }> = [];
    let frameIdx = 0;

    for (const [lab, count] of plan) {
      for (let i = 0; i < count; i++) {
        frameIdx++;
        const lm = lab === null ? null : renderHand(HANDSHAPES[lab], prof, rng);
        const t0 = performance.now();
        let raw: string | null = null;
        let conf = 0;
        if (lm !== null) {
          const pr = entry.model.predictOne(lm);
          raw = pr.label;
          conf = pr.confidence;
        }
        const { emitted } = smoother.update(raw, conf);
        let accepted = false;
        if (emitted !== null) {
          accepted = gb.add(emitted);
          log.push(`emitted ${emitted.padEnd(9)} accepted=${accepted ? "True" : "False"}`);
        }
        latencies.push(performance.now() - t0);
        framesTimeline.push({
          frame: frameIdx,
          expected: lab ?? "no-hand",
          raw,
          confidence: Number(conf.toFixed(3)),
          emitted,
          accepted,
        });
      }
    }

    const sortedLat = [...latencies].sort((a, b) => a - b);
    const meanMs = latencies.reduce((a, b) => a + b, 0) / latencies.length;
    const p95Ms = sortedLat[Math.floor(sortedLat.length * 0.95)] ?? meanMs;

    res.json({
      strict,
      modelId: entry.id,
      modelName: entry.name,
      plan: plan.map(([a, b]) => [a ?? "no-hand", b]),
      log,
      text: gb.text(),
      skipped: gb.skipped,
      frames: frameIdx,
      pipeline_ms_mean: Number(meanMs.toFixed(4)),
      pipeline_ms_p95: Number(p95Ms.toFixed(4)),
      timeline: framesTimeline,
    });
  });

  app.post("/api/playground/sample", (req, res) => {
    const body = sanitizePlainObject(req.body);
    const shape = sanitizeString(body.handshape, 32) || "HS_OPEN";
    const curls = HANDSHAPES[shape] ?? HANDSHAPES.HS_OPEN;
    const seed = Number.isFinite(Number(body.seed)) ? Math.trunc(Number(body.seed)) : 42;
    const jitterScale = Number.isFinite(Number(body.jitterScale)) ? Math.max(0.1, Math.min(8, Number(body.jitterScale))) : 1.0;
    const corruption = sanitizeString(body.corruption, 32) || "clean";
    const modelId = sanitizeString(body.modelId, 80);

    const rng = new SeededRng(seed);
    const prof = makeSigner(rng, `PLAY_${seed}`, jitterScale);
    const cleanLm = renderHand(curls, prof, rng, [0.5, 0.58]);
    let corrupted: HandLandmarks = cleanLm;

    if (corruption === "dropout") corrupted = dropout(cleanLm, rng, 4);
    else if (corruption === "jump") corrupted = jump(cleanLm, rng, 2, 0.5);
    else if (corruption === "occlusion") corrupted = occludeTips(cleanLm, rng, 2);
    else if (corruption === "flip_unlabeled") corrupted = handednessFlip(cleanLm);
    else if (corruption === "flip_with_handedness") corrupted = correctedForHandedness(handednessFlip(cleanLm), "Left");

    const quality = assessLandmarkQuality(corrupted);
    const { repaired, replacedCount } = sharedImputer.repair(corrupted);
    const entry = (modelId ? registry.get(modelId) : undefined) ?? registry.getActive();

    const predTarget = entry.model.architecture === "robust" ? corrupted : repaired ?? corrupted;
    const prediction = entry.model.predictOne(corrupted);
    let probabilities: number[] = [];
    try {
      probabilities = entry.model.predictProba([predTarget])[0] ?? [];
    } catch {
      probabilities = [];
    }

    res.json({
      handshape: shape,
      corruption,
      jitterScale,
      clean: cleanLm,
      observed: corrupted,
      repaired,
      replacedCount,
      quality,
      modelId: entry.id,
      modelName: entry.name,
      prediction,
      classes: entry.model.classes ?? [],
      probabilities,
    });
  });

  app.post("/api/evaluate", computeLimiter.middleware, (req, res) => {
    const body = sanitizePlainObject(req.body);
    const archRaw = sanitizeString(body.architecture, 20) || "logistic";
    const allowedArch = new Set<ModelArchitecture>(["logistic", "mlp", "knn", "centroid", "robust"]);
    const architecture: ModelArchitecture = allowedArch.has(archRaw as ModelArchitecture)
      ? (archRaw as ModelArchitecture)
      : "logistic";
    const seed = Number.isFinite(Number(body.seed)) ? Math.max(0, Math.min(9999, Math.trunc(Number(body.seed)))) : 0;
    const jitterScale = Number.isFinite(Number(body.jitterScale)) ? Math.max(0.2, Math.min(8, Number(body.jitterScale))) : 1.0;

    const { report } = runArchitectureEval({ architecture, seed, jitterScale });
    const dynamic = runDynamicEval(21);
    const includeSuites = Boolean(body.includeSuites);
    const noiseSweep = includeSuites ? runNoiseSweepEval(architecture, seed) : undefined;
    const stress = includeSuites ? runStressBenchmark(seed) : undefined;
    const ablation = includeSuites ? runMultimodalAblation(seed) : undefined;

    res.json({
      static: report,
      dynamic,
      noiseSweep,
      stress,
      ablation,
    });
  });

  app.get("/api/gestures/catalog", (_req, res) => {
    const rng = new SeededRng(7);
    const prof = makeSigner(rng, "CATALOG_PREVIEW", 0.1);
    prof.rotZ = 0;
    prof.tilt = [0, 0];
    prof.curlBias = [0, 0, 0, 0, 0];
    prof.curlNoise = 0;
    prof.jitter = 0;

    const staticShapes = Object.entries(HANDSHAPES).map(([name, curls]) => {
      const landmarks = renderHand(curls, prof, rng, [0.5, 0.65]);
      return {
        name,
        curls,
        landmarks,
        featureDim: handFeatures(landmarks).length,
      };
    });

    const binary = Object.entries(binaryHandshapes()).map(([name, curls]) => ({
      name,
      curls,
      landmarks: renderHand(curls, prof, rng, [0.5, 0.65]),
    }));

    const dynSample = dynamicDataset(1, 1, 21, 0.2);
    const dynamicShapes = dynSample.labels.map((name, idx) => ({
      name,
      frames: dynSample.sequences[idx],
    }));

    res.json({ staticShapes, binaryShapes: binary, dynamicShapes });
  });

  app.get("/api/datasets", (_req, res) => {
    res.json({
      records: datasetManager.list(),
      validation: datasetManager.validateAll(),
      auditLog: datasetManager.getAuditLog(),
    });
  });

  app.post("/api/datasets/ingest", computeLimiter.middleware, (req, res) => {
    const body = sanitizePlainObject(req.body);
    const records = Array.isArray(body.records) ? body.records : [];
    if (records.length === 0 || records.length > 200) {
      res.status(400).json({ error: "Provide between 1 and 200 dataset records per batch" });
      return;
    }
    const result = datasetManager.ingestRecords(records);
    res.json({
      ...result,
      records: datasetManager.list(),
      validation: datasetManager.validateAll(),
      auditLog: datasetManager.getAuditLog(),
    });
  });

  app.post("/api/datasets/review", (req, res) => {
    const body = sanitizePlainObject(req.body);
    const sampleId = sanitizeString(body.sampleId, 80);
    const decisionRaw = sanitizeString(body.decision, 20);
    const validatorId = sanitizeString(body.validatorId, 80);
    const region = sanitizeString(body.region, 80);
    const notes = sanitizeString(body.notes, 200);

    if (!sampleId || !validatorId || (decisionRaw !== "validated" && decisionRaw !== "rejected")) {
      res.status(400).json({ error: "sampleId, validatorId, and decision ('validated' | 'rejected') are required" });
      return;
    }

    const updated = datasetManager.reviewSample(sampleId, decisionRaw, validatorId, region || undefined, notes || undefined);
    if (!updated) {
      res.status(400).json({
        error: "Sample not found or blocked by governance gate (missing consent_id, consent_given, or allowed license)",
      });
      return;
    }
    res.json({
      updated,
      records: datasetManager.list(),
      validation: datasetManager.validateAll(),
      auditLog: datasetManager.getAuditLog(),
    });
  });

  app.delete("/api/datasets/:sampleId", (req, res) => {
    const sampleId = sanitizeString(req.params.sampleId, 80);
    if (!sampleId || !datasetManager.deleteSample(sampleId)) {
      res.status(404).json({ error: "Sample not found" });
      return;
    }
    res.json({
      records: datasetManager.list(),
      validation: datasetManager.validateAll(),
      auditLog: datasetManager.getAuditLog(),
    });
  });

  app.get("/api/lexicon", (_req, res) => {
    res.json({ entries: lexiconManager.list() });
  });

  app.post("/api/lexicon", (req, res) => {
    const body = sanitizePlainObject(req.body);
    const gloss = sanitizeString(body.gloss, 48).toUpperCase();
    const text = sanitizeString(body.text, 120);
    const validator = sanitizeString(body.validator, 80) || null;
    const region = sanitizeString(body.region, 80) || null;
    const validated = Boolean(body.validated && validator);

    if (!gloss || !text) {
      res.status(400).json({ error: "gloss and text are required" });
      return;
    }
    lexiconManager.upsertEntry(gloss, { text, validated, validator, region });
    res.json({ entries: lexiconManager.list() });
  });

  app.use("/demo", express.static(path.join(ROOT_DIR, "demo")));
  app.use("/data", express.static(path.join(ROOT_DIR, "data")));
  app.use("/branding", express.static(path.join(ROOT_DIR, "branding")));
  app.use("/docs", express.static(path.join(ROOT_DIR, "docs")));

  return app;
}

async function startServer() {
  const app = createApp();
  const distClient = path.join(ROOT_DIR, "dist", "client");
  const isProd = process.env.NODE_ENV === "production" && fs.existsSync(path.join(distClient, "index.html"));

  if (isProd) {
    app.use(express.static(distClient));
    app.get("/{*splat}", (_req, res) => {
      res.sendFile(path.join(distClient, "index.html"));
    });
  } else {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: "spa",
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, () => {
    console.log(`Cloud Dynasty SignBridge listening on http://localhost:${PORT}`);
  });
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  startServer().catch((err) => {
    console.error("Failed to start server:", err);
    process.exit(1);
  });
}
