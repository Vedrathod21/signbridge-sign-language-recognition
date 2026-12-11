# Security & Privacy Architecture

## 1. Local-First Camera & Media Privacy

- **Zero Raw Video Upload**: In Live Studio (`src/client/views/LiveStudioView.tsx`), webcam frames remain strictly inside the browser tab. Landmark detection runs client-side via `@mediapipe/tasks-vision` (when enabled and model weights are present locally/cached), and only numeric 21x3 hand coordinates leave the client if server inference (`/api/predict`) is invoked.
- **No Hidden Telemetry**: The server stores no camera frames, microphone audio, or user telemetry logs.
- **Explicit Consent Gate**: `DatasetManager` blocks training eligibility and approval for any sample missing explicit `consent_given`, `consent_id`, or an approved open license, and supports immediate deletion (`DELETE /api/datasets/:sampleId`) for consent revocation with audit logging.

## 2. Backend Input Validation & Hardening (`src/signbridge/security.ts`)

- **Strict Landmark Parsing (`parseLandmarksStrict`)**: Rejects non-array payloads, incorrect shape (`!== 21x3`), `NaN`/`Infinity`, and degenerate zero-scale hands with HTTP `400`.
- **Sequence Bounds (`/api/predict/sequence`)**: Caps dynamic gesture sequences between `3` and `240` frames, validating every frame strictly.
- **Batch & JSON Body Limits**: Express JSON body size is capped at `2mb`; dataset ingestion batches are capped at `1..200` records.
- **Prototype-Pollution & Control-Character Sanitization**: `sanitizePlainObject` strips `__proto__`, `constructor`, and `prototype` keys from incoming JSON bodies; `sanitizeString` strips ASCII control characters and enforces max lengths.
- **Compute Rate Limiting (`SlidingWindowRateLimiter`)**: Protects CPU-intensive routes (`/api/train`, `/api/evaluate`, `/api/datasets/ingest`) with a sliding-window limiter (`45` requests / `60s` per client IP) returning HTTP `429` when exceeded.
- **Zero Hardcoded Secrets**: No API keys, OAuth client secrets, or database credentials exist in client or server bundles.
