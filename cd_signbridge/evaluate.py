"""Signer-independent evaluation on (synthetic) data."""
from __future__ import annotations
import time
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from .classifier import StaticSignClassifier, UNKNOWN
from .governance import signer_split
from .synthetic import static_dataset, HANDSHAPES


def static_eval(seed=0, n_signers=12, per_class=20, jitter_scale=1.0, threshold=0.6):
    L, y, g = static_dataset(n_signers, per_class, seed, jitter_scale)
    tr, te = signer_split(g, 0.34, seed)
    assert not (set(g[tr]) & set(g[te])), "signer leakage"
    clf = StaticSignClassifier(threshold=threshold).fit(L[tr], y[tr])
    pred = np.array(clf.predict(L[te]))
    labels = list(HANDSHAPES)
    acc_all = accuracy_score(y[te], pred)
    kept = pred != UNKNOWN
    return {
        "seed": seed, "n_train": int(len(tr)), "n_test": int(len(te)),
        "train_signers": int(len(set(g[tr]))), "test_signers": int(len(set(g[te]))),
        "accuracy": float(acc_all), "reject_rate": float(1 - kept.mean()),
        "accuracy_on_accepted": float(accuracy_score(y[te][kept], pred[kept])) if kept.any() else 0.0,
        "macro_f1": float(f1_score(y[te], pred, labels=labels, average="macro", zero_division=0)),
        "confusion": confusion_matrix(y[te], pred, labels=labels + [UNKNOWN])[: len(labels)].tolist(),
        "labels": labels + [UNKNOWN],
    }


def repeated_eval(seeds=range(5), **kw):
    runs = [static_eval(seed=s, **kw) for s in seeds]
    acc = np.array([r["accuracy"] for r in runs])
    return {"runs": runs, "acc_mean": float(acc.mean()), "acc_std": float(acc.std()),
            "acc_min": float(acc.min()), "f1_mean": float(np.mean([r["macro_f1"] for r in runs]))}


def noise_sweep(levels=(0.5, 1, 2, 4, 6, 8), seeds=range(3)):
    out = []
    for lv in levels:
        a = [static_eval(seed=s, jitter_scale=lv)["accuracy"] for s in seeds]
        out.append({"jitter_scale": lv, "landmark_noise_sd": 0.008 * lv, "acc_mean": float(np.mean(a)), "acc_std": float(np.std(a))})
    return out


def latency_benchmark(n=300, seed=0):
    L, y, g = static_dataset(8, 15, seed)
    clf = StaticSignClassifier().fit(L, y)
    for l in L[:10]:
        clf.predict_one(l)  # warm-up
    ts = []
    for l in L[:n]:
        t = time.perf_counter(); clf.predict_one(l); ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)
    return {"n": int(len(ts)), "mean_ms": float(ts.mean()), "p95_ms": float(np.percentile(ts, 95)), "max_ms": float(ts.max())}
