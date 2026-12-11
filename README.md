# CLOUD DYNASTY · SignBridge

*Beyond Boundaries. Beyond Time.*

Open-source, consent-first, landmark-based sign-recognition research platform running on Node.js 22, Express 5, TypeScript, Vite, and React.

## Honest Scientific Scope

- **Verified only on synthetic kinematic landmarks**: The bundled evaluation artifacts (`demo/results.json`, `demo/v2_results.json`) and live training/evaluation benchmarks prove the geometry, classification, temporal DTW smoothing, imputation, and governance software pipelines on synthetic 21-point hand, 478-point face, and 33-point upper-body fixtures.
- **Indian Sign Language (ISL) status — NOT STARTED**: `HS_*`, `B*`, and `DYN_*` labels are synthetic placeholder classes, **not** ISL vocabulary. Authentic ISL recognition requires consented, open-licensed datasets validated by native Deaf signers and community governance.
- **No fabricated live telemetry**: Camera latency, FPS, and live accuracy indicators are only shown when real frames or benchmark runs produce measured values.

## Quick Start

```bash
npm install
npm test        # Runs unit + Express API integration tests (tsx --test)
npm run lint    # Runs TypeScript type & import verification (tsc --noEmit)
npm run build   # Builds React frontend into dist/client and type-checks server
npm run dev     # Starts Express + Vite middleware server on port 3000
```

In production (`NODE_ENV=production` after `npm run build`), run `npm start` (`node server.ts`).

## Architecture & Key Modules

- `server.ts` — Express 5 API server + Vite SSR-free SPA middleware on port `3000`.
- `src/signbridge/landmarks.ts` — 21-point wrist-root + middle-MCP scaling, in-plane rotation alignment, 85-d feature vector, landmark quality assessment, orientation metrics, and EMA temporal stabilizer.
- `src/signbridge/multimodal.ts` — Face (478-pt -> 7-d), upper-body pose (33-pt -> 8-d), two-hand (176-d), and weighted multimodal vector fusion.
- `src/signbridge/classifier.ts` & `models.ts` — Logistic Regression, 2-layer ReLU MLP, distance-weighted k-NN, Nearest Centroid, Robust Imputer adapter, `UNKNOWN` threshold rejection, and `ModelRegistry`.
- `src/signbridge/temporal.ts` & `robust.ts` — Sakoe-Chiba constrained Dynamic Time Warping (`DTWGestureClassifier`), majority-vote `PredictionSmoother`, `PoseImputer`, corruption simulators, and handedness correction.
- `src/signbridge/evaluation.ts` — Signer-independent `evaluateModel`, noise sweep, stress tests, and multimodal ablation benchmarks.
- `src/signbridge/governance.ts`, `dataset.ts`, `sentence.ts` — Consent, open-license (`CC-BY-4.0`, `CC-BY-SA-4.0`, `CC0-1.0`, `ODbL-1.0`), ISL placeholder isolation, native-signer review audit log, and strict/lenient gloss-to-text lexicon gating.
- `src/signbridge/security.ts` — Strict 21x3 coordinate bounds validation, prototype-pollution object sanitization, string sanitization, and sliding-window compute rate limiting.
- `src/client/` — React + Tailwind CSS v4 studio UI with Overview, Live Studio (local `@mediapipe/tasks-vision` webcam landmarking + synthetic stream), Gesture Explorer, Robustness Playground, Dataset & Governance, Training Studio, Evaluation Benchmarks, Model Registry, History, Settings, and Docs.

## Further Documentation

- [ARCHITECTURE.md](./ARCHITECTURE.md)
- [SECURITY.md](./SECURITY.md)
- [docs/API_REFERENCE.md](./docs/API_REFERENCE.md)
- [docs/GOVERNANCE.md](./docs/GOVERNANCE.md)
