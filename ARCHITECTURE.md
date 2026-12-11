# SignBridge System Architecture

## 1. Runtime Topology

Cloud Dynasty SignBridge runs as a unified Node.js 22 HTTP application (`server.ts`):

- **Development (`npm run dev`)**: Express 5 serves `/api/*` endpoints and static verification assets (`/demo`, `/data`, `/branding`, `/docs`), while mounting Vite in `middlewareMode` (`hmr: false`) for `/src/client/*`.
- **Production (`npm run build && npm start`)**: Vite compiles the React + Tailwind v4 SPA into `dist/client`, served by Express alongside all `/api/*` inference, training, evaluation, and governance endpoints on port `3000`.

## 2. Landmark Geometry & Feature Pipeline

1. **Validation (`validateLandmarks`, `assessLandmarkQuality`)**: Verifies exact `(21, 3)` shape, finite numbers, bounding-box span, and minimum wrist-to-middle-MCP scale (`>= 1e-6`). Degenerate hands are rejected before feature extraction.
2. **Normalization (`normalizeHand`)**: Centers wrist landmark `0` at origin, divides by distance `||p[9] - p[0]||`, and optionally rotates in the XY plane so `wrist -> middle_mcp` aligns consistently.
3. **85-d Feature Vector (`handFeatures`)**:
   - `60` normalized `(x, y, z)` coordinates for landmarks `1..20`
   - `10` pairwise fingertip distances across thumb/index/middle/ring/pinky tips `[4, 8, 12, 16, 20]`
   - `15` intra-finger joint angles (`3` per finger)
4. **Multimodal Fusion (`multimodal.ts`)**:
   - Two-hand features (`176-d`: left `85-d` + right `85-d` + left/right presence + relative wrist vector/distance)
   - Face non-manual cues (`7-d`: lip opening, mouth width, left/right brow elevation, left/right eye openness, head roll)
   - Upper-body pose (`8-d`: normalized wrist coordinates, elbow angles, wrist-nose height offsets)

## 3. Model Architectures & Registry

All static models implement `BaseSignModel` in `src/signbridge/models.ts`:

- `logistic` (`StaticSignClassifier`): Standardized multinomial logistic regression via gradient descent with L2 regularization.
- `mlp` (`MLPSignClassifier`): Two-hidden-layer (`64 -> 32`) ReLU neural classifier trained with SGD + L2 weight decay.
- `knn` (`KNNClassifier`): Distance-weighted `k=5` nearest neighbor classifier on standardized 85-d features.
- `centroid` (`NearestCentroidClassifier`): Standardized class centroids with softmax distance probabilities.
- `robust` (`RobustStaticClassifier`): `PoseImputer` repairs dropped/corrupted coordinates using nearest-template landmarks prior to logistic classification.
- `DTWGestureClassifier` (`temporal.ts`): Dynamic Time Warping classifier over resampled multi-frame trajectories for dynamic gestures (`DYN_*`).

`ModelRegistry` maintains seeded synthetic baseline models and dynamically registers/activates models trained through `/api/train`.

## 4. Governance & Lexicon Gating

- `DatasetManager` enforces `consent_given === true`, non-empty `consent_id`, allowed open licenses (`CC-BY-4.0`, `CC-BY-SA-4.0`, `CC0-1.0`, `ODbL-1.0`), and native-signer validation before a sample is considered trainable.
- Synthetic labels (`HS_*`, `DYN_*`) are explicitly blocked from being ingested under `language_code: "ISL"`.
- `GlossBuffer` supports `strict` mode (drops unvalidated glosses unless validated by a named consultant) and `lenient` inspection mode (marks unvalidated glosses with `*`).
