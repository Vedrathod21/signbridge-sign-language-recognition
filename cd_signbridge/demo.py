"""Reproducible demo: python -m cd_signbridge.demo  (writes ./demo/*). All data is SYNTHETIC."""
from __future__ import annotations
import json, os, platform, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from .evaluate import repeated_eval, noise_sweep, latency_benchmark
from .synthetic import static_dataset, dynamic_dataset, HANDSHAPES, make_signer, render_hand
from .classifier import StaticSignClassifier
from .temporal import DTWGestureClassifier
from .sentence import Lexicon, GlossBuffer
from .speech import NullSpeech
from .pipeline import SignPipeline
from .governance import signer_split

THEMES = {"dark": dict(bg="#030509", fg="#D9E0E8", mut="#929CAB", acc="#C8A96B", blue="#315D91", card="#101827"),
          "light": dict(bg="#F4F3EF", fg="#080F1D", mut="#5B6676", acc="#9A7B3F", blue="#315D91", card="#FFFFFF")}


def _style(th):
    plt.rcParams.update({"figure.facecolor": th["bg"], "axes.facecolor": th["bg"], "axes.edgecolor": th["mut"],
                         "text.color": th["fg"], "axes.labelcolor": th["fg"], "xtick.color": th["mut"], "ytick.color": th["mut"]})


def chart_confusion(res, path, theme):
    th = THEMES[theme]; _style(th)
    cm = np.array(res["confusion"]); labs = [l.replace("HS_", "") for l in res["labels"]]
    fig, ax = plt.subplots(figsize=(6.2, 5.2)); ax.imshow(cm, cmap="Blues" if theme == "light" else "cividis")
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labs) - 1)); ax.set_yticklabels(labs[:-1], fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]: ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color=th["acc"] if i != j else th["fg"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True (unseen signers)")
    ax.set_title("Static handshapes - signer-independent (synthetic)", fontsize=10, color=th["acc"])
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def chart_noise(sweep, path, theme):
    th = THEMES[theme]; _style(th)
    x = [s["landmark_noise_sd"] for s in sweep]; y = [s["acc_mean"] * 100 for s in sweep]; e = [s["acc_std"] * 100 for s in sweep]
    fig, ax = plt.subplots(figsize=(6.2, 3.6)); ax.errorbar(x, y, yerr=e, color=th["acc"], marker="o", capsize=3)
    ax.axhline(100 / len(HANDSHAPES), color=th["mut"], ls="--", lw=0.8); ax.text(x[0], 100 / len(HANDSHAPES) + 2, "chance (1/9)", color=th["mut"], fontsize=8)
    ax.set_xlabel("Landmark noise SD (fraction of image width)"); ax.set_ylabel("Accuracy on unseen signers (%)"); ax.set_ylim(0, 105)
    ax.set_title("Robustness to landmark jitter (synthetic)", fontsize=10, color=th["acc"])
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def chart_arch(path, theme):
    th = THEMES[theme]; _style(th)
    layers = [("Input", "Camera\nframes"), ("Vision", "MediaPipe\nlandmarks\n(live: unverified)"),
              ("Features", "Normalise\n85-d vector"), ("Recognition", "Static classifier\n+ DTW gestures"),
              ("Stabilise", "Confidence gate\n+ smoother"), ("Language", "Lexicon gate\n(validated only)"),
              ("Output", "Text + speech\ninterface")]
    fig, ax = plt.subplots(figsize=(10, 3.0)); ax.axis("off"); w, gap = 0.125, 0.0175
    for i, (t, s) in enumerate(layers):
        x = 0.005 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.2), w, 0.6, boxstyle="round,pad=0.005,rounding_size=0.015", fc=th["card"], ec=th["acc"], lw=1, transform=ax.transAxes))
        ax.text(x + w / 2, 0.68, t, ha="center", va="center", fontsize=10, weight="bold", color=th["acc"], transform=ax.transAxes)
        ax.text(x + w / 2, 0.40, s, ha="center", va="center", fontsize=7.5, color=th["fg"], transform=ax.transAxes)
        if i < len(layers) - 1: ax.annotate("", xy=(x + w + gap, 0.5), xytext=(x + w, 0.5), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color=th["mut"], lw=1))
    ax.text(0.5, 0.05, "Governance (consent, licence, native-signer validation) gates data in and glosses out", ha="center", fontsize=8, color=th["mut"], transform=ax.transAxes)
    fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)


def chart_stress(v2, path, theme):
    th = THEMES[theme]; _style(th)
    conds = list(v2["stress"]); nice = [c.replace("_", "\n") for c in conds]; x = np.arange(len(conds)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(x - w / 2, [v2["stress"][c]["baseline"] * 100 for c in conds], w, label="v0.1 baseline", color=th["mut"])
    ax.bar(x + w / 2, [v2["stress"][c]["robust"] * 100 for c in conds], w, label="v0.2 robust", color=th["acc"])
    ax.set_xticks(x); ax.set_xticklabels(nice, fontsize=7); ax.set_ylabel("Accuracy, unseen signers (%)"); ax.set_ylim(0, 108)
    ax.legend(fontsize=8, facecolor=th["bg"], edgecolor=th["mut"]); ax.set_title("Tracking-failure stress test (synthetic)", fontsize=10, color=th["acc"])
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def chart_ablation(v2, path, theme):
    th = THEMES[theme]; _style(th)
    items = [("Same hand shape,\ndifferent face:\nmanual only", v2["nonmanual"]["manual_only"]), ("+ face cues", v2["nonmanual"]["manual_plus_face"]),
             ("Two hands:\nright hand only", v2["twohand"]["right_only"]), ("both hands", v2["twohand"]["both_hands"])]
    fig, ax = plt.subplots(figsize=(7, 3.6)); cols = [th["mut"], th["acc"], th["mut"], th["acc"]]
    ax.bar(range(4), [v * 100 for _, v in items], color=cols); ax.set_xticks(range(4)); ax.set_xticklabels([k for k, _ in items], fontsize=7)
    for i, (_, v) in enumerate(items): ax.text(i, v * 100 + 2, f"{v*100:.0f}%", ha="center", fontsize=8, color=th["fg"])
    ax.set_ylim(0, 112); ax.set_ylabel("Accuracy, unseen signers (%)"); ax.set_title("Why non-manual and two-hand features matter (synthetic by construction)", fontsize=9, color=th["acc"])
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def stream_demo():
    L, y, _ = static_dataset(10, 15, seed=11)
    clf = StaticSignClassifier().fit(L, y)
    lex = Lexicon.from_json(os.path.join(os.path.dirname(__file__), "..", "data", "lexicon_demo.json"))
    sp, gb = NullSpeech(), GlossBuffer(lex, strict=False)
    pipe = SignPipeline(clf, gb, sp)
    rng = np.random.default_rng(2026); prof = make_signer(rng, "UNSEEN_SIGNER")
    plan = [("HS_OPEN", 10), (None, 6), ("HS_FIST", 10), (None, 6), ("HS_PEACE", 10), (None, 6), ("HS_CLAW", 10)]  # CLAW not in lexicon
    log = []
    for lab, n in plan:
        for _ in range(n):
            r = pipe.process(None if lab is None else render_hand(HANDSHAPES[lab], prof, rng))
            if r["emitted"]: log.append(f"emitted {r['emitted']:<9} accepted={r['accepted']}")
    return {"plan": [(a or "no-hand", b) for a, b in plan], "log": log, "text": gb.text(), "spoken": sp.spoken,
            "skipped": gb.skipped, "frames": sum(n for _, n in plan),
            "pipeline_ms_mean": float(np.mean(pipe.latencies_ms)), "pipeline_ms_p95": float(np.percentile(pipe.latencies_ms, 95))}


def dynamic_eval():
    S, y, g = dynamic_dataset(8, 5, seed=21)
    tr, te = signer_split(g, 0.25, 21)
    clf = DTWGestureClassifier().fit([S[i] for i in tr], y[tr])
    t = time.perf_counter(); pred = np.array(clf.predict([S[i] for i in te])); dt = (time.perf_counter() - t) / len(te)
    return {"n_train": int(len(tr)), "n_test": int(len(te)), "accuracy": float(np.mean(pred == y[te])),
            "classes": sorted(set(y)), "ms_per_query": dt * 1000}


def main(out="demo"):
    os.makedirs(out, exist_ok=True)
    rep = repeated_eval(range(5)); sweep = noise_sweep(); lat = latency_benchmark(); stream = stream_demo(); dyn = dynamic_eval()
    from .evaluate_v2 import run_all
    v2 = run_all(); json.dump(v2, open(os.path.join(out, "v2_results.json"), "w"), indent=2)
    res = {"v2": v2, "data_note": "ALL RESULTS USE SYNTHETIC HAND LANDMARKS - not real people, not ISL.",
           "env": {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_note": "sandbox CPU, desktop Python - NOT a phone"},
           "static": {k: v for k, v in rep.items() if k != "runs"}, "static_run0": rep["runs"][0], "noise_sweep": sweep,
           "latency": lat, "dynamic": dyn, "stream": stream}
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=2)
    for th in ("dark", "light"):
        chart_confusion(rep["runs"][0], os.path.join(out, f"confusion_{th}.png"), th)
        chart_noise(sweep, os.path.join(out, f"noise_{th}.png"), th)
        chart_arch(os.path.join(out, f"architecture_{th}.png"), th)
        chart_stress(v2, os.path.join(out, f"stress_{th}.png"), th)
        chart_ablation(v2, os.path.join(out, f"ablation_{th}.png"), th)
    open(os.path.join(out, "stream_log.txt"), "w").write("\n".join(stream["log"]) + f"\nTEXT: {stream['text']}\nSKIPPED: {stream['skipped']}\n")
    from .report_html import build
    build(res, out)
    print(json.dumps({"static_acc_mean": res["static"]["acc_mean"], "dynamic_acc": dyn["accuracy"], "stream_text": stream["text"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "demo")
