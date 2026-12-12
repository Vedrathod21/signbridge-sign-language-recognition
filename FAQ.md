# 🧑‍🔬 Frequently Asked Questions (FAQ) — Cloud Dynasty · SignBridge

---

## General Questions

### What is Cloud Dynasty · SignBridge?
**Cloud Dynasty · SignBridge** is an open-source, consent-first, landmark-based sign-recognition research platform. It implements invariant 21-point hand geometry, multimodal face/pose feature fusion, multiple TypeScript classifiers (Logistic, MLP, k-NN, Nearest Centroid, Robust Imputer, and DTW), temporal smoothing, and strict dataset governance inside a unified Node.js, Express, and React web studio.

### Why was this project created?
SignBridge was created to prove how a transparent, privacy-respecting, ethically governed sign-recognition pipeline can be engineered without exaggerating accuracy claims. Specifically, it distinguishes **synthetic benchmark verification** from authentic sign-language datasets (such as Indian Sign Language, which remains marked **NOT STARTED** until consented, native-signer-validated data exists).

### Who can use this project?
- **Developers & ML Engineers** studying geometric landmark normalization, DTW sequence matching, and pose imputation.
- **Accessibility Researchers & Educators** prototyping consent-first dataset governance and strict gloss-to-text lexicon gating.
- **Students & Open-Source Contributors** learning full-stack TypeScript, React, Express 5, and browser-side `@mediapipe/tasks-vision`.

---

## Installation Questions

### How do I install this project?
1. Clone the repository:
   ```bash
   git clone https://github.com/Vedrathod21/signbridge-sign-language-recognition.git
   cd signbridge-sign-language-recognition
   ```
2. Install dependencies:
   ```bash
   npm install
   ```
3. Run tests and start the local server:
   ```bash
   npm test
   npm run dev
   ```
4. Open `http://localhost:3000` in a modern browser.

### What are the requirements?
- **Node.js:** Version `22.0.0` or newer (used natively to run `server.ts` and `tsx` test suites).
- **npm:** Included with Node.js.
- **Modern Browser:** Chromium, Firefox, or Safari with WebGL/WASM support (webcam and Web Speech API are optional and only used in **Live Studio**).

---

## Technical Questions

### Which technologies are used?
- **Backend & ML Engine:** Node.js 22, Express 5, TypeScript `5.9`
- **Frontend UI:** React 19, Vite 8, Tailwind CSS v4, Lucide React
- **Browser Vision & Speech:** `@mediapipe/tasks-vision` (optional client-side hand landmarking) and browser `window.speechSynthesis`
- **Deployment & Testing:** Node built-in test runner via `tsx --test` and Vercel configuration (`vercel.json` + `api/index.ts`)

### Can I modify the source code?
Yes. Every part of the geometry pipeline (`src/signbridge/`), REST server (`server.ts`), and React UI (`src/client/`) is modular TypeScript so you can add new architectures, corruptions, lexicon entries, or UI panels easily.

### Does it support APIs?
Yes. SignBridge exposes a full JSON REST API under `/api/*`, including:
- `GET /api/health`, `GET /api/models`, `GET /api/gestures/catalog`
- `POST /api/train`, `POST /api/predict`, `POST /api/predict/sequence`, `POST /api/stream`, `POST /api/playground/sample`
- `POST /api/evaluate` (confusion matrix, stress tests, noise sweep, multimodal ablation)
- `GET/POST/DELETE /api/datasets/*` and `GET/POST /api/lexicon`

See [docs/API_REFERENCE.md](./docs/API_REFERENCE.md) for full route details.

---

## Contribution Questions

### How can I contribute?
Fork the repository, create a feature or fix branch, implement your changes cleanly, verify `npm test`, `npm run lint`, and `npm run build`, and submit a Pull Request. Full steps are documented in [CONTRIBUTING.md](./CONTRIBUTING.md).

### How can I report bugs?
Open a GitHub Issue using the structured template at [`.github/ISSUE_TEMPLATE/bug_report.md`](./.github/ISSUE_TEMPLATE/bug_report.md) and include reproduction steps, environment details, and error logs.

### Support
- Review the technical docs in [ARCHITECTURE.md](./ARCHITECTURE.md), [SECURITY.md](./SECURITY.md), and [docs/GOVERNANCE.md](./docs/GOVERNANCE.md).
- Connect with the maintainer via [AUTHOR/ABOUT.md](./AUTHOR/ABOUT.md) or star the GitHub repository to support ongoing open-source work.
