"""Tracking-failure simulation and repair. All corruptions are SYNTHETIC approximations of
failures seen in real hand trackers (dropped points, jumps, handedness flips, occlusion, blur)."""
from __future__ import annotations
import numpy as np
from .landmarks import FINGERS, mirror_left_to_right, normalize_hand
from .classifier import StaticSignClassifier, UNKNOWN

CHAINS = [(0,) + FINGERS[n] for n in FINGERS]  # wrist -> 4 joints
BONES = [(c[k], c[k + 1]) for c in CHAINS for k in range(4)]  # (parent, child)
_SKIP = {0, 9}  # never corrupted: wrist and middle MCP define scale


def dropout(lm, rng, k=4):
    out = np.array(lm, float); idx = rng.choice([i for i in range(21) if i not in _SKIP], k, replace=False)
    out[idx] = np.nan; return out


def jump(lm, rng, k=2, mag=0.5):
    """Tracker jumps: k landmarks displaced by ~mag hand-sizes."""
    out = np.array(lm, float); s = np.linalg.norm(out[9] - out[0])
    idx = rng.choice([i for i in range(21) if i not in _SKIP], k, replace=False)
    out[idx] += rng.normal(0, mag * s, (k, 3)); return out


def occlude_tips(lm, rng, k=2):
    """k fingertips snap to their DIP joint (hidden finger end)."""
    out = np.array(lm, float)
    for t in rng.choice([4, 8, 12, 16, 20], k, replace=False):
        out[t] = out[t - 1] + rng.normal(0, 1e-3, 3)
    return out


def motion_blur(lm, rng, amount=0.25):
    out = np.array(lm, float); s = np.linalg.norm(out[9] - out[0])
    d = rng.normal(size=3); d[2] = 0; d = d / np.linalg.norm(d) * amount * s
    return 0.5 * (out + (out + d))  # smear: mean of frame and shifted frame


def handedness_flip(lm, rng=None):
    out = np.array(lm, float); out[:, 0] = 1.0 - out[:, 0]; return out


CORRUPTIONS = {"dropout": dropout, "jump": jump, "occlusion": occlude_tips, "blur": motion_blur, "flip": handedness_flip}


class PoseImputer:
    """Nearest-pose imputation. Stores normalised clean training poses; for a query, finds the
    closest pose using a capped (outlier-robust) distance over valid joints, then replaces only
    joints that are missing or disagree strongly. Clean input is left untouched.
    Output is in the normalised frame (wrist at origin, scale 1, aligned), which hand_features
    leaves unchanged."""

    def __init__(self, cap: float = 0.6, thr: float = 0.45, topk: int = 3):
        self.cap, self.thr, self.topk, self.T = cap, thr, topk, None

    def fit(self, landmarks):
        self.T = np.array([normalize_hand(l, True) for l in landmarks]); return self

    def repair(self, lm):
        """-> (repaired or None if wrist/middle-MCP unusable, n_joints_replaced)."""
        p = np.asarray(lm, float)
        if p.shape != (21, 3) or not np.all(np.isfinite(p[[0, 9]])) or np.linalg.norm(p[9] - p[0]) < 1e-9:
            return None, 0
        valid = np.all(np.isfinite(p), axis=1)
        q = np.where(valid[:, None], p, p[0])          # placeholder for NaN rows
        qn = normalize_hand(q, True)
        d = np.linalg.norm(self.T - qn[None], axis=2)  # (N,21)
        d = np.where(valid[None], d, 0.0)
        cost = np.minimum(d, self.cap).sum(axis=1)
        best = np.argsort(cost)[: self.topk]
        ref = np.median(self.T[best], axis=0)
        resid = np.linalg.norm(ref - qn, axis=1)
        bad = (~valid) | (resid > self.thr)
        out = qn.copy(); out[bad] = ref[bad]
        return out, int(bad.sum())


class RobustStaticClassifier:
    """PoseImputer + augmentation-trained StaticSignClassifier. Handles dropped/jumping/occluded
    landmarks and (optionally) unlabeled left/right flips."""

    def __init__(self, threshold=0.6, aug_per_sample=2, seed=0, flip_aug=False):
        self.threshold, self.aug, self.seed, self.flip_aug = threshold, aug_per_sample, seed, flip_aug
        self.imputer, self.clf = PoseImputer(), StaticSignClassifier(threshold)

    def fit(self, landmarks, labels):
        rng = np.random.default_rng(self.seed); labels = np.asarray(labels)
        self.imputer.fit(landmarks)
        X, Y = list(landmarks), list(labels)
        fns = [dropout, jump, occlude_tips, motion_blur] + ([handedness_flip] if self.flip_aug else [])
        for lm, lab in zip(landmarks, labels):
            for _ in range(self.aug):
                x = fns[rng.integers(len(fns))](lm, rng)
                r, _ = self.imputer.repair(x)
                if r is not None:
                    X.append(r); Y.append(lab)
        self.clf.fit(np.array(X), np.array(Y)); return self

    def predict_one(self, lm):
        r, n = self.imputer.repair(lm)
        if r is None:
            return UNKNOWN, 0.0, None
        return self.clf.predict_one(r)

    def predict(self, lms):
        return [self.predict_one(l)[0] for l in lms]


def corrected_for_handedness(lm, handedness: str | None):
    """Mirror left hands so one model serves both hands. handedness from the tracker."""
    return mirror_left_to_right(lm) if handedness == "Left" else np.asarray(lm, float)
