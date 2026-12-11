"""Dynamic-gesture recognition (DTW template matching) and stream smoothing."""
from __future__ import annotations
from collections import Counter, deque
import numpy as np
from .landmarks import curl_proxy, hand_scale
from .classifier import UNKNOWN


def sequence_features(seq) -> np.ndarray:
    """(T,21,3) landmarks -> (T,7): wrist xy displacement from frame 0 in hand-size units + 5 curl values."""
    seq = np.asarray(seq, float)
    s = float(np.median([hand_scale(f) for f in seq]))
    disp = (seq[:, 0, :2] - seq[0, 0, :2]) / max(s, 1e-6)
    curls = np.array([curl_proxy(f) for f in seq])
    return np.hstack([disp, curls])


def dtw_distance_reference(a: np.ndarray, b: np.ndarray, band: float = 0.5) -> float:
    """Straightforward O(n*m) Python loops. Kept as the correctness oracle for the fast version."""
    n, m = len(a), len(b)
    w = max(int(band * max(n, m)), abs(n - m)) + 1
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - w), min(m, i + w) + 1):
            c = float(np.linalg.norm(a[i - 1] - b[j - 1]))
            D[i, j] = c + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m] / (n + m))


def dtw_distance(a: np.ndarray, b: np.ndarray, band: float = 0.5) -> float:
    """Anti-diagonal (wavefront) vectorised DTW. Numerically identical to the reference."""
    from scipy.spatial.distance import cdist
    n, m = len(a), len(b)
    w = max(int(band * max(n, m)), abs(n - m)) + 1
    C = cdist(a, b)
    ii, jj = np.indices((n, m))
    C[np.abs(ii - jj) > w - 1 + 1] = np.inf  # same band as reference: |i-j| <= w
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for k in range(2, n + m + 1):
        lo, hi = max(1, k - m), min(n, k - 1)
        i = np.arange(lo, hi + 1); j = k - i
        D[i, j] = C[i - 1, j - 1] + np.minimum(np.minimum(D[i - 1, j], D[i, j - 1]), D[i - 1, j - 1])
    return float(D[n, m] / (n + m))


def resample(seq: np.ndarray, length: int) -> np.ndarray:
    """Linear time-resample a (T,d) feature sequence to fixed length (speed + normalisation)."""
    seq = np.asarray(seq, float)
    if len(seq) == length:
        return seq
    x = np.linspace(0, 1, len(seq)); xn = np.linspace(0, 1, length)
    return np.stack([np.interp(xn, x, seq[:, k]) for k in range(seq.shape[1])], axis=1)


class DTWGestureClassifier:
    def __init__(self, band: float = 0.5, reject_factor: float = 1.5, resample_len: int | None = 20):
        self.band, self.reject_factor, self.resample_len = band, reject_factor, resample_len
        self.templates, self.labels, self.reject_dist = [], [], np.inf

    def _f(self, seq):
        f = sequence_features(seq)
        return resample(f, self.resample_len) if self.resample_len else f

    def fit(self, sequences, labels):
        self.templates = [self._f(s) for s in sequences]
        self.labels = list(labels)
        nn = []
        for i, t in enumerate(self.templates):  # leave-one-out nearest same-class distance
            ds = [dtw_distance(t, o, self.band) for j, o in enumerate(self.templates)
                  if j != i and self.labels[j] == self.labels[i]]
            nn.append(min(ds) if ds else 0.0)
        self.reject_dist = float(np.max(nn) * self.reject_factor)
        return self

    def predict_one(self, seq):
        q = self._f(seq)
        best = {}
        for t, l in zip(self.templates, self.labels):
            d = dtw_distance(q, t, self.band)
            best[l] = min(best.get(l, np.inf), d)
        ranked = sorted(best.items(), key=lambda kv: kv[1])
        (l1, d1), d2 = ranked[0], (ranked[1][1] if len(ranked) > 1 else np.inf)
        conf = float(1 - d1 / d2) if np.isfinite(d2) and d2 > 0 else 1.0
        return (l1 if d1 <= self.reject_dist else UNKNOWN), conf, d1

    def predict(self, seqs):
        return [self.predict_one(s)[0] for s in seqs]


class PredictionSmoother:
    """Emit a token once when a label dominates a sliding window; re-arm after the hand
    leaves for `release` frames or the label changes. Suppresses single-frame flicker."""

    def __init__(self, window=7, min_votes=5, min_conf=0.6, release=5):
        self.window, self.min_votes, self.min_conf, self.release = window, min_votes, min_conf, release
        self.buf = deque(maxlen=window)
        self.last_emitted, self.missing = None, 0

    def update(self, label, conf):
        if label is None:  # no hand in frame
            self.missing += 1
            if self.missing >= self.release:
                self.buf.clear(); self.last_emitted = None
            return None, None
        self.missing = 0
        self.buf.append((label, conf))
        votes = Counter(l for l, _ in self.buf if l != UNKNOWN)
        if not votes:
            return None, None
        top, n = votes.most_common(1)[0]
        mean_conf = float(np.mean([c for l, c in self.buf if l == top]))
        if n >= self.min_votes and mean_conf >= self.min_conf and top != self.last_emitted:
            self.last_emitted = top
            return top, mean_conf
        return None, top if n >= self.min_votes else None
