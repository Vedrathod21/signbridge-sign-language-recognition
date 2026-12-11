# SignBridge REST API Reference

Base URL (local dev & prod): `http://localhost:3000/api`

| Method | Path | Purpose | Rate Limited |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | Runtime status, port, active model ID & count | No |
| `GET` | `/api/results` | Precomputed synthetic baseline evaluation JSON (`demo/results.json`) | No |
| `GET` | `/api/v2` | Precomputed synthetic v0.2 benchmark JSON (`demo/v2_results.json`) | No |
| `GET` | `/api/models` | List registered model artifacts and active selection | No |
| `POST` | `/api/models/activate` | Activate model `{ id }` | No |
| `DELETE` | `/api/models/:id` | Remove non-sole model artifact | No |
| `POST` | `/api/train` | Train `{ architecture, seed, jitterScale, threshold, testFraction, name, activate }` on synthetic signer-split data | Yes |
| `POST` | `/api/predict` | Classify single `(21, 3)` hand landmarks `{ landmarks, modelId?, threshold? }` | No |
| `POST` | `/api/predict/sequence` | Classify dynamic sequence `{ sequence: [frame...] }` (3..240 frames) via DTW | No |
| `POST` | `/api/stream` | Execute 58-frame temporal smoothing & gloss buffer simulation `{ strict, modelId?, threshold?, window?, minVotes? }` | No |
| `POST` | `/api/playground/sample` | Generate synthetic handshape with optional corruption (`clean`, `dropout`, `jump`, `occlusion`, `flip_unlabeled`, `flip_with_handedness`) & imputer repair | No |
| `POST` | `/api/evaluate` | Run signer-independent evaluation (`static`, `dynamic`, plus optional `includeSuites: true` for noise sweep, stress benchmark & multimodal ablation) | Yes |
| `GET` | `/api/gestures/catalog` | Return canonical landmarks for 9 `HS_*`, 32 binary `B*`, and 4 dynamic `DYN_*` classes | No |
| `GET` | `/api/datasets` | List governed manifest records, validation summary, and audit log | No |
| `POST` | `/api/datasets/ingest` | Ingest 1..200 metadata records with ISL placeholder rejection | Yes |
| `POST` | `/api/datasets/review` | Approve or reject pending sample `{ sampleId, decision, validatorId, region?, notes? }` | No |
| `DELETE` | `/api/datasets/:sampleId` | Delete sample (consent revocation) and record audit event | No |
| `GET` | `/api/lexicon` | List lexicon gloss entries and validation metadata | No |
| `POST` | `/api/lexicon` | Upsert gloss mapping `{ gloss, text, validated, validator?, region? }` | No |
