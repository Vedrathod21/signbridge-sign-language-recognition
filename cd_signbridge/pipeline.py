"""Real-time per-frame pipeline: landmarks -> classify -> smooth -> gloss buffer -> speech."""
from __future__ import annotations
import time
from .classifier import StaticSignClassifier
from .temporal import PredictionSmoother
from .sentence import GlossBuffer


class SignPipeline:
    def __init__(self, clf: StaticSignClassifier, glosses: GlossBuffer, speech=None, smoother=None):
        self.clf, self.glosses = clf, glosses
        self.speech, self.smoother = speech, smoother or PredictionSmoother(min_conf=clf.threshold)
        self.latencies_ms = []

    def process(self, lm):
        """lm: (21,3) landmarks or None when no hand detected."""
        t0 = time.perf_counter()
        if lm is None:
            raw, conf = None, 0.0
        else:
            raw, conf, _ = self.clf.predict_one(lm)
        emitted, _ = self.smoother.update(raw, conf)
        accepted = False
        if emitted is not None:
            accepted = self.glosses.add(emitted)
            if accepted and self.speech:
                self.speech.say(self.glosses.lex.entries[emitted].text)
        self.latencies_ms.append((time.perf_counter() - t0) * 1000)
        return {"raw": raw, "confidence": conf, "emitted": emitted, "accepted": accepted}
