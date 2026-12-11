"""v0.2 evaluations: stress/repair, large vocabulary, non-manual cues, two hands, speed, ONNX parity."""
from __future__ import annotations
import os, tempfile, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .synthetic import static_dataset, binary_handshapes, HANDSHAPES, make_signer, render_hand, dynamic_dataset
from .governance import signer_split
from .classifier import StaticSignClassifier
from .robust import RobustStaticClassifier, CORRUPTIONS, corrected_for_handedness, handedness_flip
from .neural import MLPSignClassifier, OnnxRunner
from .landmarks import hand_features
from .multimodal import face_features, pose_features, two_hand_features, render_face, render_pose
from .temporal import DTWGestureClassifier, dtw_distance, dtw_distance_reference, sequence_features


def stress_eval(seeds=(0, 1, 2)):
    conds = ["clean", "dropout", "jump", "occlusion", "blur", "flip_unlabeled", "flip_with_handedness"]
    acc = {c: {"baseline": [], "robust": []} for c in conds}
    for sd in seeds:
        L, y, g = static_dataset(12, 20, sd); tr, te = signer_split(g, 0.34, sd)
        base = StaticSignClassifier().fit(L[tr], y[tr]); rob = RobustStaticClassifier().fit(L[tr], y[tr])
        rng = np.random.default_rng(100 + sd)
        for c in conds:
            if c == "clean": xs = list(L[te])
            elif c == "flip_unlabeled": xs = [handedness_flip(l) for l in L[te]]
            elif c == "flip_with_handedness": xs = [corrected_for_handedness(handedness_flip(l), "Left") for l in L[te]]
            else: xs = [CORRUPTIONS[c](l, rng) for l in L[te]]
            for name, m in (("baseline", base), ("robust", rob)):
                pred = np.array(m.predict(xs)); acc[c][name].append(float(np.mean(pred == y[te])))
    return {c: {k: float(np.mean(v)) for k, v in d.items()} for c, d in acc.items()}


def vocab_eval(seed=0):
    hs = binary_handshapes(); L, y, g = static_dataset(14, 12, seed, handshapes=hs); tr, te = signer_split(g, 0.3, seed)
    lin = StaticSignClassifier().fit(L[tr], y[tr]); mlp = MLPSignClassifier().fit(L[tr], y[tr])
    return {"n_classes": len(hs), "n_test": int(len(te)), "linear": float(np.mean(np.array(lin.predict(L[te])) == y[te])),
            "mlp": float(np.mean(np.array(mlp.predict(L[te])) == y[te]))}


def _fit_lr(Xtr, ytr, Xte, yte):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(Xtr, ytr)
    return float(np.mean(m.predict(Xte) == yte))


def nonmanual_eval(seed=0, n_signers=12, per_class=15):
    """Same handshape, different expression => different gloss. Manual-only cannot separate them."""
    rng = np.random.default_rng(seed); shapes = ["HS_OPEN", "HS_POINT", "HS_FIST"]; exprs = ["neutral", "question", "negation"]
    Xm, Xf, Xp, y, g = [], [], [], [], []
    for s in range(n_signers):
        prof = make_signer(rng, f"N{s:02d}"); roll0 = rng.normal(0, 0.05)
        for hs in shapes:
            for ex in exprs:
                for _ in range(per_class):
                    pos = (rng.uniform(0.55, 0.75), rng.uniform(0.45, 0.65)); h = render_hand(HANDSHAPES[hs], prof, rng, pos)
                    Xm.append(hand_features(h)); Xf.append(face_features(render_face(ex, rng, roll0 + rng.normal(0, 0.03))))
                    Xp.append(pose_features(render_pose(pos, rng))); y.append(f"{hs}|{ex}"); g.append(prof.signer_id)
    Xm, Xf, Xp, y, g = map(np.array, (Xm, Xf, Xp, y, g)); tr, te = signer_split(g, 0.34, seed)
    return {"n_classes": len(set(y)), "manual_only": _fit_lr(Xm[tr], y[tr], Xm[te], y[te]),
            "manual_plus_face": _fit_lr(np.hstack([Xm, Xf])[tr], y[tr], np.hstack([Xm, Xf])[te], y[te]),
            "manual_face_pose": _fit_lr(np.hstack([Xm, Xf, Xp])[tr], y[tr], np.hstack([Xm, Xf, Xp])[te], y[te]),
            "chance": 1 / len(set(y)), "ceiling_manual_only": 1 / len(exprs)}


def twohand_eval(seed=0, n_signers=12, per_class=15):
    """Class = (left shape, right shape). Right-hand-only features cannot know the left hand."""
    rng = np.random.default_rng(seed); shapes = ["HS_OPEN", "HS_POINT", "HS_FIST"]; Xr, Xb, y, g = [], [], [], []
    for s in range(n_signers):
        prof = make_signer(rng, f"T{s:02d}")
        for a in shapes:
            for b in shapes:
                for _ in range(per_class):
                    l = render_hand(HANDSHAPES[a], prof, rng, (rng.uniform(.25, .4), rng.uniform(.5, .7)))
                    r = render_hand(HANDSHAPES[b], prof, rng, (rng.uniform(.6, .75), rng.uniform(.5, .7)))
                    Xr.append(hand_features(r)); Xb.append(two_hand_features(l, r)); y.append(f"{a}+{b}"); g.append(prof.signer_id)
    Xr, Xb, y, g = map(np.array, (Xr, Xb, y, g)); tr, te = signer_split(g, 0.34, seed)
    return {"n_classes": len(set(y)), "right_only": _fit_lr(Xr[tr], y[tr], Xr[te], y[te]), "both_hands": _fit_lr(Xb[tr], y[tr], Xb[te], y[te]),
            "chance": 1 / len(set(y))}


def speed_eval():
    rng = np.random.default_rng(0); a = rng.normal(size=(40, 7)); b = rng.normal(size=(36, 7))
    def tm(f, n=30):
        t = time.perf_counter(); [f(a, b) for _ in range(n)]; return (time.perf_counter() - t) / n * 1000
    ref, fast = tm(dtw_distance_reference), tm(dtw_distance)
    diff = max(abs(dtw_distance(x, y) - dtw_distance_reference(x, y)) for x, y in
               [(rng.normal(size=(rng.integers(8, 45), 7)), rng.normal(size=(rng.integers(8, 45), 7))) for _ in range(30)])
    S, y, g = dynamic_dataset(8, 5, seed=21); tr, te = signer_split(g, 0.25, 21); out = {}
    for name, rl in (("fast_dtw_full_length", None), ("fast_dtw_resampled_20", 20)):
        c = DTWGestureClassifier(resample_len=rl).fit([S[i] for i in tr], y[tr]); t = time.perf_counter()
        p = np.array(c.predict([S[i] for i in te])); out[name] = {"acc": float(np.mean(p == y[te])), "ms_per_query": (time.perf_counter() - t) / len(te) * 1000}
    return {"pair_ref_ms": ref, "pair_fast_ms": fast, "pair_speedup": ref / fast, "max_abs_diff_vs_reference": float(diff), "gesture_query": out}


def onnx_eval(seed=0):
    L, y, g = static_dataset(12, 20, seed); tr, te = signer_split(g, 0.34, seed); m = MLPSignClassifier().fit(L[tr], y[tr])
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.onnx"); size = m.export_onnx(p); r = OnnxRunner(p, m.classes_)
        X = m._X(L[te]); a, b = r.predict_proba(X), m.predict_proba_features(X)
        t = time.perf_counter(); [r.predict_proba(X[i:i + 1]) for i in range(300)]; ms = (time.perf_counter() - t) / 300 * 1000
    return {"bytes": int(size), "max_abs_prob_diff": float(np.abs(a - b).max()), "argmax_agreement": float(np.mean(a.argmax(1) == b.argmax(1))),
            "mlp_accuracy": float(np.mean(np.array(m.classes_)[a.argmax(1)] == y[te])), "onnx_ms_per_frame": ms, "hidden": list(m.hidden)}


def run_all():
    return {"stress": stress_eval(), "vocab32": vocab_eval(), "nonmanual": nonmanual_eval(), "twohand": twohand_eval(),
            "speed": speed_eval(), "onnx": onnx_eval()}
