import os, tempfile, unittest
import numpy as np
from cd_signbridge.temporal import dtw_distance, dtw_distance_reference, resample
from cd_signbridge.synthetic import static_dataset, binary_handshapes, HANDSHAPES, make_signer, render_hand
from cd_signbridge.governance import signer_split
from cd_signbridge.classifier import StaticSignClassifier
from cd_signbridge.robust import PoseImputer, RobustStaticClassifier, dropout, jump, handedness_flip, corrected_for_handedness
from cd_signbridge.multimodal import (face_features, pose_features, two_hand_features, render_face, render_pose,
                                      FACE_DIM, POSE_DIM, TWO_HAND_DIM)
from cd_signbridge.neural import MLPSignClassifier, OnnxRunner, _varint
from cd_signbridge import evaluate_v2 as ev


class TestFastDTW(unittest.TestCase):
    def test_matches_reference_exactly(self):
        rng = np.random.default_rng(0)
        for _ in range(40):
            a = rng.normal(size=(rng.integers(5, 45), 7)); b = rng.normal(size=(rng.integers(5, 45), 7))
            self.assertAlmostEqual(dtw_distance(a, b), dtw_distance_reference(a, b), places=10)

    def test_is_faster(self):
        import time
        rng = np.random.default_rng(1); a = rng.normal(size=(40, 7)); b = rng.normal(size=(36, 7))
        t = time.perf_counter(); [dtw_distance_reference(a, b) for _ in range(15)]; r = time.perf_counter() - t
        t = time.perf_counter(); [dtw_distance(a, b) for _ in range(15)]; f = time.perf_counter() - t
        self.assertGreater(r / f, 1.5)

    def test_resample(self):
        x = np.c_[np.linspace(0, 1, 33), np.linspace(5, 6, 33)]; y = resample(x, 20)
        self.assertEqual(y.shape, (20, 2)); np.testing.assert_allclose(y[[0, -1]], x[[0, -1]])


class TestRobust(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        L, y, g = static_dataset(10, 14, 4); tr, te = signer_split(g, 0.3, 4)
        cls.L, cls.y, cls.tr, cls.te = L, y, tr, te
        cls.base = StaticSignClassifier().fit(L[tr], y[tr]); cls.rob = RobustStaticClassifier().fit(L[tr], y[tr])
        cls.rng = np.random.default_rng(3)

    def test_imputer_leaves_clean_alone_and_fills_nan(self):
        imp = PoseImputer().fit(self.L[self.tr])
        n = [imp.repair(l)[1] for l in self.L[self.te][:60]]
        self.assertLessEqual(np.mean(np.array(n) == 0), 1.0); self.assertLessEqual(np.mean(n), 1.0)
        out, k = imp.repair(dropout(self.L[0], self.rng, 5))
        self.assertTrue(np.all(np.isfinite(out))); self.assertGreaterEqual(k, 5)

    def test_unusable_anchor_returns_none(self):
        imp = PoseImputer().fit(self.L[self.tr]); bad = self.L[0].copy(); bad[9] = np.nan
        self.assertIsNone(imp.repair(bad)[0])
        self.assertEqual(self.rob.predict_one(bad)[0], "UNKNOWN")

    def test_dropout_baseline_fails_robust_works(self):
        xs = [dropout(l, self.rng) for l in self.L[self.te]]; yt = self.y[self.te]
        self.assertLess(np.mean(np.array(self.base.predict(xs)) == yt), 0.1)
        self.assertGreater(np.mean(np.array(self.rob.predict(xs)) == yt), 0.85)

    def test_jump_robust_not_worse_and_clean_cost_small(self):
        xs = [jump(l, self.rng) for l in self.L[self.te]]; yt = self.y[self.te]
        self.assertGreaterEqual(np.mean(np.array(self.rob.predict(xs)) == yt), np.mean(np.array(self.base.predict(xs)) == yt) - 0.01)
        clean_b = np.mean(np.array(self.base.predict(self.L[self.te])) == yt)
        clean_r = np.mean(np.array(self.rob.predict(self.L[self.te])) == yt)
        self.assertGreater(clean_r, clean_b - 0.03)

    def test_handedness_correction_is_exact(self):
        l = self.L[0]; np.testing.assert_allclose(corrected_for_handedness(handedness_flip(l), "Left"), l, atol=1e-12)
        np.testing.assert_allclose(corrected_for_handedness(l, "Right"), l)


class TestMultimodal(unittest.TestCase):
    def setUp(self): self.rng = np.random.default_rng(0)

    def test_face_dims_invariance_and_expression_signal(self):
        f = render_face("neutral", self.rng); a = face_features(f); self.assertEqual(a.shape, (FACE_DIM,))
        g = f.copy(); g[:, :2] = g[:, :2] * 1.8 + 0.1; g[f == 0] = 0
        np.testing.assert_allclose(face_features(g)[:6], a[:6], atol=1e-9)
        q = np.mean([face_features(render_face("question", self.rng))[2] for _ in range(20)])
        n = np.mean([face_features(render_face("negation", self.rng))[2] for _ in range(20)])
        self.assertGreater(q, n + 0.3)

    def test_face_pose_validation(self):
        with self.assertRaises(ValueError): face_features(np.zeros((478, 3)))
        with self.assertRaises(ValueError): face_features(np.zeros((10, 3)))
        with self.assertRaises(ValueError): pose_features(np.zeros((33, 3)))

    def test_pose_invariance(self):
        p = render_pose((0.7, 0.45), self.rng); a = pose_features(p); self.assertEqual(a.shape, (POSE_DIM,))
        q = p.copy(); nz = p != 0; q[:, :2] = np.where(nz[:, :2], p[:, :2] * 2 + 0.2, 0)
        np.testing.assert_allclose(pose_features(q), a, atol=1e-9)

    def test_two_hand_shape_and_presence(self):
        prof = make_signer(self.rng, "x"); l = render_hand(HANDSHAPES["HS_OPEN"], prof, self.rng, (0.3, 0.6)); r = render_hand(HANDSHAPES["HS_FIST"], prof, self.rng, (0.7, 0.6))
        both = two_hand_features(l, r); one = two_hand_features(None, r)
        self.assertEqual(both.shape, (TWO_HAND_DIM,)); self.assertTrue(np.all(one[:85] == 0)); self.assertEqual(list(one[170:172]), [0, 1])
        self.assertGreater(both[-1], 0)

    def test_nonmanual_cues_resolve_manual_ambiguity(self):
        r = ev.nonmanual_eval(n_signers=8, per_class=8)
        self.assertLess(r["manual_only"], r["ceiling_manual_only"] + 0.08); self.assertGreater(r["manual_plus_face"], r["manual_only"] + 0.4)

    def test_two_hands_resolve_ambiguity(self):
        r = ev.twohand_eval(n_signers=8, per_class=8)
        self.assertLess(r["right_only"], 0.45); self.assertGreater(r["both_hands"], 0.9)


class TestVocabAndOnnx(unittest.TestCase):
    def test_binary_vocab(self):
        v = binary_handshapes(); self.assertEqual(len(v), 32); self.assertEqual(len(set(v.values())), 32)

    def test_varint_encoding(self):
        self.assertEqual(_varint(1), b"\x01"); self.assertEqual(_varint(300), b"\xac\x02")

    def test_onnx_matches_sklearn_and_loads(self):
        L, y, g = static_dataset(8, 12, 9); tr, te = signer_split(g, 0.3, 9)
        m = MLPSignClassifier(hidden=(32, 16)).fit(L[tr], y[tr])
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.onnx"); self.assertGreater(m.export_onnx(p), 1000)
            r = OnnxRunner(p, m.classes_); X = m._X(L[te]); a, b = r.predict_proba(X), m.predict_proba_features(X)
        self.assertLess(np.abs(a - b).max(), 1e-4); self.assertEqual(float(np.mean(a.argmax(1) == b.argmax(1))), 1.0)
        np.testing.assert_allclose(a.sum(1), 1.0, atol=1e-5)

    def test_mlp_signer_independent(self):
        L, y, g = static_dataset(10, 12, 2); tr, te = signer_split(g, 0.3, 2)
        m = MLPSignClassifier(hidden=(64, 32)).fit(L[tr], y[tr])
        self.assertGreater(np.mean(np.array(m.predict(L[te])) == y[te]), 0.9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
