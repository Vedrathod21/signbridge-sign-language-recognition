import os, tempfile, unittest
import numpy as np
from cd_signbridge.landmarks import normalize_hand, hand_features, FEATURE_DIM, validate_landmarks, curl_proxy
from cd_signbridge.synthetic import HANDSHAPES, hand_model, make_signer, render_hand, static_dataset, dynamic_dataset
from cd_signbridge.classifier import StaticSignClassifier, UNKNOWN
from cd_signbridge.temporal import DTWGestureClassifier, PredictionSmoother, dtw_distance, sequence_features
from cd_signbridge.governance import DatasetManifest, SampleRecord, signer_split
from cd_signbridge.sentence import Lexicon, GlossBuffer
from cd_signbridge.speech import NullSpeech
from cd_signbridge.pipeline import SignPipeline


def _hand(label="HS_OPEN", seed=1):
    rng = np.random.default_rng(seed)
    return render_hand(HANDSHAPES[label], make_signer(rng, "T"), rng)


class TestLandmarks(unittest.TestCase):
    def test_shape_validation(self):
        with self.assertRaises(ValueError): validate_landmarks(np.zeros((20, 3)))
        bad = np.zeros((21, 3)); bad[3, 1] = np.nan
        with self.assertRaises(ValueError): validate_landmarks(bad)

    def test_degenerate_hand_rejected(self):
        with self.assertRaises(ValueError): normalize_hand(np.zeros((21, 3)))

    def test_translation_and_scale_invariance(self):
        h = _hand(); f1 = hand_features(h)
        f2 = hand_features(h * 2.7 + np.array([0.3, -0.2, 0.0]))
        self.assertEqual(f1.shape, (FEATURE_DIM,))
        np.testing.assert_allclose(f1, f2, atol=1e-9)

    def test_inplane_rotation_invariance_when_aligned(self):
        h = _hand(); a = 0.6
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        np.testing.assert_allclose(hand_features(h), hand_features(h @ R.T), atol=1e-9)

    def test_curl_proxy_orders_open_vs_fist(self):
        self.assertLess(curl_proxy(hand_model(HANDSHAPES["HS_OPEN"])).mean(),
                        curl_proxy(hand_model(HANDSHAPES["HS_FIST"])).mean())


class TestStatic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        L, y, g = static_dataset(10, 12, seed=3)
        tr, te = signer_split(g, 0.3, 3)
        cls.clf = StaticSignClassifier().fit(L[tr], y[tr]); cls.L, cls.y, cls.te = L, y, te

    def test_signer_independent_accuracy(self):
        pred = np.array(self.clf.predict(self.L[self.te]))
        self.assertGreaterEqual(float(np.mean(pred == self.y[self.te])), 0.90)

    def test_rejects_garbage_or_degenerate(self):
        rng = np.random.default_rng(0)
        self.assertEqual(self.clf.predict_one(np.zeros((21, 3)))[0], UNKNOWN)
        strict = StaticSignClassifier(threshold=0.99).fit(self.L, self.y)
        rejected = sum(strict.predict_one(rng.uniform(0, 1, (21, 3)))[0] == UNKNOWN for _ in range(30))
        self.assertGreaterEqual(rejected, 25)

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.joblib"); self.clf.save(p)
            c2 = StaticSignClassifier.load(p)
            np.testing.assert_allclose(self.clf.predict_proba(self.L[:5]), c2.predict_proba(self.L[:5]))


class TestTemporal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        S, y, g = dynamic_dataset(6, 4, seed=5)
        tr = [i for i, s in enumerate(g) if s < "D04"]; te = [i for i, s in enumerate(g) if s >= "D04"]
        cls.clf = DTWGestureClassifier().fit([S[i] for i in tr], y[tr])
        cls.S, cls.y, cls.te = S, y, te

    def test_dtw_identity_and_symmetry(self):
        a = sequence_features(self.S[0]); b = sequence_features(self.S[5])
        self.assertAlmostEqual(dtw_distance(a, a), 0.0)
        self.assertAlmostEqual(dtw_distance(a, b), dtw_distance(b, a), places=9)

    def test_dynamic_signer_independent(self):
        pred = np.array(self.clf.predict([self.S[i] for i in self.te]))
        self.assertGreaterEqual(float(np.mean(pred == self.y[self.te])), 0.85)

    def test_smoother_suppresses_flicker_and_emits_once(self):
        sm = PredictionSmoother(window=7, min_votes=5, min_conf=0.6, release=3)
        stream = ["A"] * 3 + ["B"] + ["A"] * 6          # single-frame flicker 'B'
        out = [sm.update(l, 0.9)[0] for l in stream]
        self.assertEqual([o for o in out if o], ["A"])
        for _ in range(3): sm.update(None, 0.0)         # hand leaves -> re-arm
        out2 = [sm.update("A", 0.9)[0] for _ in range(6)]
        self.assertEqual([o for o in out2 if o], ["A"])

    def test_smoother_ignores_low_confidence(self):
        sm = PredictionSmoother(min_conf=0.6)
        self.assertEqual([sm.update("A", 0.3)[0] for _ in range(10)], [None] * 10)


class TestGovernance(unittest.TestCase):
    def rec(self, **kw):
        base = dict(sample_id="1", signer_id="s1", label="X", consent_id="c1", consent_given=True,
                    license="CC-BY-4.0", validation_status="validated", validated_by="deaf_consultant_1")
        base.update(kw); return SampleRecord(**base)

    def test_valid_manifest(self):
        self.assertEqual(DatasetManifest([self.rec()]).validate(), [])

    def test_missing_consent_flagged_and_not_trainable(self):
        m = DatasetManifest([self.rec(consent_given=False, consent_id=None)])
        self.assertTrue(any("consent" in e for e in m.validate()))
        self.assertEqual(m.trainable(), [])

    def test_validated_requires_validator_and_license_allowed(self):
        errs = DatasetManifest([self.rec(validated_by=None, license="proprietary")]).validate()
        self.assertEqual(len(errs), 2)

    def test_pending_not_trainable_and_json_roundtrip(self):
        m = DatasetManifest([self.rec(sample_id="2", validation_status="pending", validated_by=None)])
        self.assertEqual(m.trainable(), [])
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.json"); m.to_json(p)
            self.assertEqual(DatasetManifest.from_json(p).records, m.records)

    def test_signer_split_no_overlap(self):
        g = np.repeat([f"s{i}" for i in range(8)], 5)
        tr, te = signer_split(g, 0.25, 1)
        self.assertFalse(set(g[tr]) & set(g[te])); self.assertGreater(len(te), 0)
        with self.assertRaises(ValueError): signer_split(np.array(["a"] * 4))


class TestSentencePipeline(unittest.TestCase):
    def lex(self):
        return Lexicon({"HS_OPEN": {"text": "open-hand", "validated": True, "validator": "consultant_1"},
                        "HS_FIST": {"text": "fist", "validated": False}})

    def test_strict_mode_blocks_unvalidated(self):
        b = GlossBuffer(self.lex(), strict=True)
        self.assertTrue(b.add("HS_OPEN")); self.assertFalse(b.add("HS_FIST")); self.assertFalse(b.add("NOPE"))
        self.assertEqual(b.text(), "open-hand"); self.assertEqual(b.skipped, ["HS_FIST", "NOPE"])

    def test_lenient_mode_marks_unvalidated(self):
        b = GlossBuffer(self.lex(), strict=False); b.add("HS_OPEN"); b.add("HS_FIST")
        self.assertEqual(b.text(), "open-hand fist*")

    def test_end_to_end_stream(self):
        L, y, g = static_dataset(8, 12, seed=7)
        clf = StaticSignClassifier().fit(L, y)
        sp = NullSpeech(); gb = GlossBuffer(self.lex(), strict=False)
        pipe = SignPipeline(clf, gb, sp)
        rng = np.random.default_rng(99); prof = make_signer(rng, "NEW")
        frames = [render_hand(HANDSHAPES["HS_OPEN"], prof, rng) for _ in range(10)] + [None] * 6 + \
                 [render_hand(HANDSHAPES["HS_FIST"], prof, rng) for _ in range(10)]
        for f in frames: pipe.process(f)
        self.assertEqual(gb.glosses, ["HS_OPEN", "HS_FIST"])
        self.assertEqual(sp.spoken, ["open-hand", "fist"])
        self.assertEqual(len(pipe.latencies_ms), len(frames))


class TestMediaPipeAdapter(unittest.TestCase):
    def test_missing_model_gives_clear_error(self):
        from cd_signbridge.mediapipe_adapter import HandLandmarkExtractor
        with self.assertRaises(FileNotFoundError) as cm:
            HandLandmarkExtractor("/nonexistent/hand_landmarker.task")
        self.assertIn("hand_landmarker.task", str(cm.exception))

    def test_mediapipe_package_importable(self):
        import mediapipe  # noqa: F401


if __name__ == "__main__":
    unittest.main(verbosity=2)
