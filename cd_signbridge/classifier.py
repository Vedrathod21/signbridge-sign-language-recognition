"""Static handshape classifier with confidence thresholding and open-set rejection."""
from __future__ import annotations
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .landmarks import hand_features

UNKNOWN = "UNKNOWN"


class StaticSignClassifier:
    def __init__(self, threshold: float = 0.60, align: bool = True, C: float = 1.0):
        self.threshold, self.align = threshold, align
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        self.classes_ = None

    def _X(self, landmarks):
        return np.array([hand_features(l, self.align) for l in landmarks])

    def fit(self, landmarks, labels):
        self.model.fit(self._X(landmarks), labels)
        self.classes_ = list(self.model.classes_)
        return self

    def predict_proba(self, landmarks) -> np.ndarray:
        return self.model.predict_proba(self._X(landmarks))

    def predict_one(self, lm):
        """-> (label_or_UNKNOWN, confidence, best_label). Degenerate input -> UNKNOWN, 0.0."""
        try:
            pr = self.predict_proba([lm])[0]
        except ValueError:
            return UNKNOWN, 0.0, None
        i = int(np.argmax(pr))
        best, conf = self.classes_[i], float(pr[i])
        return (best if conf >= self.threshold else UNKNOWN), conf, best

    def predict(self, landmarks):
        return [self.predict_one(l)[0] for l in landmarks]

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "StaticSignClassifier":
        return joblib.load(path)
