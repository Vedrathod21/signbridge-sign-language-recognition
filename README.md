# 🚀 CLOUD DYNASTY · SignBridge

*Beyond Boundaries. Beyond Time.*

**GitHub Keywords / Topics:** `sign-language-recognition` `mediapipe` `computer-vision` `typescript` `react` `express` `machine-learning` `accessibility` `consent-first-ai` `dynamic-time-warping` `landmark-detection` `open-source`

---

## 📌 What is this project?

**Cloud Dynasty · SignBridge** is an open-source, consent-first, landmark-based sign-language recognition research platform built with Node.js 22, Express 5, TypeScript, Vite, and React. It helps developers, accessibility researchers, and engineers build, benchmark, and audit transparent hand-landmark recognition pipelines—while enforcing strict scientific honesty between synthetic kinematic test fixtures and real-world sign language data.

> **Honest Scientific Scope:** Current bundled models and evaluation suites are verified **only on synthetic hand, face, and upper-body landmark fixtures** (`HS_*`, `B*`, `DYN_*` placeholders). Authentic Indian Sign Language (ISL) recognition is **NOT STARTED**—real ISL requires consented, open-licensed datasets validated by native Deaf signers and community governance.

---

## 🎯 Problem Statement

Many users and developers building sign-language AI tools face critical challenges such as:

- **Opaque "black-box" claims** that confuse synthetic landmark accuracy with real-world Deaf communication readiness.
- **Privacy and biometric risk** caused by uploading raw webcam video feeds to remote servers.
- **Unstable real-time inference** when MediaPipe hand landmarks jitter, drop out, occlude, or flip handedness.
- **Missing ethical dataset governance**, including lack of revocable informed consent, open-license verification, and native-signer lexicon validation.

---

## ✨ Features

- **Live Recognition Studio:** Browser-local webcam preview with optional client-side `@mediapipe/tasks-vision` `HandLandmarker` extraction (zero raw video uploaded), live FPS/latency telemetry (shown only when measured), editable gloss buffer, Web Speech synthesis, and a 58-frame synthetic stream simulator.
- **Multi-Architecture ML Engine (TypeScript):** Train and compare `Logistic Regression`, `2-Layer ReLU MLP (64x32)`, `Distance-Weighted k-NN`, `Nearest Centroid`, `Robust PoseImputer + Logistic`, and Sakoe-Chiba constrained `Dynamic Time Warping (DTW)` for dynamic gestures (`DYN_*`).
- **Invariant 85-D Landmark Geometry:** Wrist-centered, middle-MCP scaled, and XY-aligned 21-point hand feature vectors plus multimodal fusion (`7-d` face mesh cues, `8-d` upper-body pose cues, and `176-d` two-hand features).
- **Robustness Playground:** Test landmark dropout, coordinate jump, fingertip occlusion, and handedness flips alongside nearest-template `PoseImputer` repair.
- **Evaluation & Research Center:** Serves pre-generated baseline benchmark charts (`demo/*_dark.png`, `*_light.png`) and executes live signer-independent evaluations (`confusion matrix`, `macro P/R/F1`, `noise sweep`, `stress benchmark`, and `multimodal ablation`) with JSON export.
- **Consent & Governance Gate:** Enforces `consent_given`, traceable `consent_id`, approved open licenses (`CC-BY-4.0`, `CC-BY-SA-4.0`, `CC0-1.0`, `ODbL-1.0`), strict separation blocking `HS_*`/`DYN_*` placeholders under `ISL`, native-signer review audit logs, and strict vs. lenient lexicon gating.
- **Dual-Theme Studio UI & Hardened API:** Cloud Dynasty dark/light themes (`--cd-*`), strict `21x3` coordinate validation, prototype-pollution protection, and sliding-window rate limiting on compute routes.

---

## 🛠️ Tech Stack

- **Runtime & Backend:** Node.js `>=22.0.0`, Express 5, TypeScript `5.9`
- **Frontend:** React 19, Vite 8, Tailwind CSS v4, Lucide Icons
- **Vision & Speech (Browser-Side):** `@mediapipe/tasks-vision`, Web Speech API (`speechSynthesis`)
- **Testing & Deployment:** `tsx --test` (unit + Express API integration tests), Vercel serverless entrypoint (`api/index.ts` + `vercel.json`)

---

## 📥 Installation

### Prerequisites

- **Node.js** `22.0.0` or higher
- **npm** (comes with Node.js)

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/Vedrathod21/signbridge-sign-language-recognition.git
cd signbridge-sign-language-recognition

# 2. Install dependencies
npm install

# 3. Verify tests, types, and production build
npm test
npm run lint
npm run build
```

---

## 🚀 How to Use

### Run Locally (Development)

```bash
npm run dev
```

Open `http://localhost:3000` in your browser. Express serves `/api/*` and `/demo/*` assets while Vite serves the React workspace.

### Run Production Build Locally

```bash
npm run build
NODE_ENV=production npm start
```

### Key Workflows in the App

1. **Overview & Model Registry:** Inspect verified synthetic baselines and switch or export metadata for active classifiers (`/api/models`).
2. **Live Studio:** Run the deterministic **58-Frame Synthetic Stream** or start your local camera to test browser-side landmark detection and strict/lenient gloss gating.
3. **Training & Evaluation:** Train new architectures (`logistic`, `mlp`, `knn`, `centroid`, `robust`) with signer-independent splits and inspect live confusion matrices, stress benchmarks, and multimodal ablations.
4. **Datasets & Governance:** Ingest sample manifests, test the ISL placeholder gate, and approve/reject/revoke consent records.

Further technical guides: [ARCHITECTURE.md](./ARCHITECTURE.md) · [SECURITY.md](./SECURITY.md) · [docs/API_REFERENCE.md](./docs/API_REFERENCE.md) · [docs/GOVERNANCE.md](./docs/GOVERNANCE.md)

---

## 🏗️ Project Architecture

The project follows a modular architecture:

- **Input Layer:** Browser webcam frames processed locally via `@mediapipe/tasks-vision` (or synthetic kinematic hand/face/pose generators in `src/signbridge/synthetic.ts` & `multimodal.ts`), strictly validated in `21x3` shape by `validateLandmarks` and `parseLandmarksStrict` (`src/signbridge/security.ts`).
- **Processing Layer:** Translation-, scale-, and rotation-invariant normalization (`normalizeHand`), `85-d` geometric feature extraction (`handFeatures`), EMA temporal stabilization (`TemporalLandmarkStabilizer`), and corrupted landmark repair (`PoseImputer` in `src/signbridge/robust.ts`).
- **Logic Layer:** Modular classifiers (`StaticSignClassifier`, `MLPSignClassifier`, `KNNClassifier`, `NearestCentroidClassifier`, `RobustStaticClassifier`, `DTWGestureClassifier`), `PredictionSmoother`, `GlossBuffer` strict/lenient lexicon gate (`sentence.ts`), `DatasetManager` consent/license governance (`dataset.ts`), and Express 5 REST handlers (`server.ts`, `api/index.ts`).
- **Output Layer:** Dual-theme React 19 studio interface (`src/client/`), real-time predicted gloss display with Web Speech synthesis, interactive JSON evaluation exports, and preserved dark/light research benchmark charts (`demo/`).

---

## 💡 Why use this project?

- **Zero Fake Claims:** Separates proven synthetic pipeline verification from uncollected real-world sign language models.
- **Privacy by Architecture:** Video never leaves the user's browser; only numeric coordinates reach inference endpoints when live prediction is enabled.
- **Production-Clean Codebase:** Runs end-to-end in TypeScript across client, Express server, automated tests, and Vercel deployment with zero Python runtime dependency.
- **Built for Ethical Governance:** Consent revocation, open-license enforcement, and native-signer review workflows are first-class code paths—not afterthoughts.

---

## ❓ Frequently Asked Questions (FAQ)

### What is this project?
Cloud Dynasty · SignBridge is a modular, consent-first landmark recognition toolkit and research web studio that demonstrates hand-shape classification, temporal DTW gesture recognition, occlusion repair, and ethical dataset governance on synthetic kinematic fixtures.

### Is this project free?
Yes. SignBridge is an open-source project and is free to study, run locally, extend, and deploy.

### How can I install it?
Ensure Node.js `>=22` is installed, clone the repository, run `npm install`, and start the app with `npm run dev`.

### Can developers contribute?
Yes! Contributions to accessibility research, landmark robustness, TypeScript classifiers, UI/UX, documentation, and verified open-licensed governance workflows are welcome. See [CONTRIBUTING.md](./CONTRIBUTING.md).

### Is it suitable for beginners?
Yes. Every pipeline stage—normalization, 85-d geometry, classifiers, smoothing, and governance checks—is cleanly modularized in readable TypeScript with automated tests (`tests/signbridge.test.ts`).

More answers are available in [FAQ.md](./FAQ.md).

---

## 🤝 Contributing

Contributions are warmly welcomed! Please read [CONTRIBUTING.md](./CONTRIBUTING.md) before opening a Pull Request, and make sure `npm test`, `npm run lint`, and `npm run build` pass cleanly.

---

## 🐛 Issues and Feedback

Found a bug, dependency issue, or unexpected behavior? Please open an issue using our template in [`.github/ISSUE_TEMPLATE/bug_report.md`](./.github/ISSUE_TEMPLATE/bug_report.md) with reproduction steps and logs.

---

## 📄 License

Open-source repository maintained by **Rathod Ved Manishkumar** ([AUTHOR/ABOUT.md](./AUTHOR/ABOUT.md)). Refer to the repository license metadata on GitHub; dataset governance restricts trainable data submissions to approved open licenses (`CC-BY-4.0`, `CC-BY-SA-4.0`, `CC0-1.0`, `ODbL-1.0`).

---

## ⭐ Support

If you find **Cloud Dynasty · SignBridge** useful for research, learning, or accessible software engineering, please consider giving the repository a **Star ⭐** on GitHub and sharing feedback!
