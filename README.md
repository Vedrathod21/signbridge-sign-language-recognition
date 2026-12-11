# CLOUD DYNASTY · SignBridge
*Beyond Boundaries. Beyond Time.*

Open-source, consent-first, landmark-based sign-recognition toolkit.

## Honest scope
Verified on **synthetic** hand landmarks only. It proves the *software pipeline*. It does **not** recognise
Indian Sign Language. `HS_*` / `DYN_*` labels are generic placeholders, not ISL signs.
Real ISL needs consented, native-signer-validated data and Deaf-community governance.

## Run
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v     # 40 tests
python -m cd_signbridge.demo demo           # regenerates demo/ (results.json, charts, index.html)
open demo/index.html
```

## v0.2 additions (all verified on synthetic data only)
- `robust.py` tracking-failure simulation + nearest-pose imputer + robust classifier
- `temporal.py` vectorised DTW (matches reference) + resampling
- `multimodal.py` face (478-pt), pose (33-pt) and two-hand features
- `neural.py` MLP + dependency-free ONNX export, checked against onnxruntime
- `evaluate_v2.py` stress, vocabulary, ablation, speed and ONNX evaluations

## Layout
- `cd_signbridge/landmarks.py` normalisation + 85-d features
- `cd_signbridge/synthetic.py` kinematic synthetic hands (test data only)
- `cd_signbridge/classifier.py` static classifier + UNKNOWN rejection
- `cd_signbridge/temporal.py` DTW dynamic gestures + stream smoother
- `cd_signbridge/governance.py` consent/licence/validation manifest + signer-independent split
- `cd_signbridge/sentence.py` lexicon gate (strict mode refuses unvalidated glosses)
- `cd_signbridge/pipeline.py` per-frame pipeline; `speech.py` output interface
- `cd_signbridge/mediapipe_adapter.py` live-camera adapter (**live detection not verified**)
- `branding/tokens.css` Cloud Dynasty design tokens

## Using real MediaPipe
Download `hand_landmarker.task` from the official MediaPipe docs, then
`HandLandmarkExtractor("hand_landmarker.task").extract(rgb_frame)` returns (21,3) landmarks for the pipeline.
