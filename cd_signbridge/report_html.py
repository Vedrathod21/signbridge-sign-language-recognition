"""Builds the Cloud Dynasty-branded static demo page (no external requests required)."""
import base64, html, os


def _b64(p):
    return "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()


def build(res, out):
    tokens = open(os.path.join(os.path.dirname(__file__), "..", "branding", "tokens.css")).read()
    s, d, st, lat = res["static"], res["dynamic"], res["stream"], res["latency"]
    imgs = {k: _b64(os.path.join(out, f"{k}_dark.png")) for k in ("architecture", "confusion", "noise", "stress", "ablation")}
    import re
    try: ntests = re.search(r"Ran (\d+) tests", open(os.path.join(out, "test_report.txt")).read()).group(1)
    except Exception: ntests = "?"
    v2 = res["v2"]; o = v2["onnx"]; sp = v2["speed"]
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cloud Dynasty SignBridge - Verified Demo</title>
<style>{tokens}
*{{box-sizing:border-box}}body{{margin:0;background:var(--cd-black);color:var(--cd-silver);font-family:var(--cd-body);line-height:1.6}}
.wrap{{max-width:1100px;margin:auto;padding:0 24px}}header{{position:sticky;top:0;background:#080F1Dcc;backdrop-filter:blur(10px);border-bottom:1px solid var(--cd-border);z-index:5}}
header .wrap{{display:flex;justify-content:space-between;align-items:center;height:56px}}.mark{{font-family:var(--cd-label);letter-spacing:.3em;font-size:12px;color:var(--cd-silver)}}
nav a{{font-family:var(--cd-label);font-size:11px;letter-spacing:.15em;color:var(--cd-platinum);text-decoration:none;margin-left:20px}}nav a:hover{{color:var(--cd-gold)}}
.hero{{padding:110px 0 70px;background:linear-gradient(180deg,var(--cd-black),var(--cd-midnight))}}.eyebrow{{font-family:var(--cd-label);font-size:11px;letter-spacing:.3em;color:var(--cd-gold)}}
h1{{font-family:var(--cd-heading);font-weight:400;font-size:clamp(40px,7vw,84px);line-height:1.02;margin:.3em 0;color:var(--cd-ivory)}}h1 em{{font-family:var(--cd-display);color:var(--cd-gold)}}
h2{{font-family:var(--cd-heading);font-weight:400;font-size:38px;color:var(--cd-ivory);margin:0 0 .4em}}.num{{font-family:var(--cd-label);color:var(--cd-gold);font-size:12px;letter-spacing:.3em}}
section{{padding:70px 0;border-top:1px solid var(--cd-border)}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:16px}}
.card{{background:var(--cd-surface);border:1px solid var(--cd-border);border-radius:var(--cd-radius);padding:22px}}.big{{font-family:var(--cd-display);font-size:44px;color:var(--cd-gold);line-height:1}}
.lab{{font-family:var(--cd-label);font-size:11px;letter-spacing:.12em;color:var(--cd-muted);text-transform:uppercase;margin-top:8px}}
.warn{{border:1px solid var(--cd-gold);border-radius:var(--cd-radius);padding:16px 20px;color:var(--cd-ivory);background:#C8A96B14}}
img{{max-width:100%;border-radius:var(--cd-radius);border:1px solid var(--cd-border)}}pre{{background:var(--cd-midnight);border:1px solid var(--cd-border);border-radius:var(--cd-radius);padding:16px;overflow:auto;font-family:var(--cd-label);font-size:12px;color:var(--cd-platinum)}}
table{{width:100%;border-collapse:collapse;font-size:14px}}td,th{{border-bottom:1px solid var(--cd-border);padding:10px 8px;text-align:left}}th{{font-family:var(--cd-label);font-size:11px;letter-spacing:.12em;color:var(--cd-gold);font-weight:400}}
.v{{color:#7fd4a0}}.p{{color:var(--cd-gold)}}.n{{color:#e08a8a}}footer{{padding:60px 0;text-align:center;font-family:var(--cd-label);letter-spacing:.3em;font-size:11px;color:var(--cd-muted)}}
@media (prefers-reduced-motion:no-preference){{.hero .wrap{{animation:f 1.2s ease both}}@keyframes f{{from{{opacity:0;transform:translateY(12px)}}}}}}
</style></head><body>
<header><div class="wrap"><span class="mark">CLOUD DYNASTY</span><nav><a href="#results">RESULTS</a><a href="#v2">V0.2</a><a href="#status">STATUS</a><a href="#stream">STREAM</a></nav></div></header>
<div class="hero"><div class="wrap"><div class="eyebrow">01 · THE ENTRANCE · SIGNBRIDGE</div>
<h1>Breaking communication barriers, <em>built with the community.</em></h1>
<p style="max-width:640px;color:var(--cd-platinum)">An open-source, consent-first, mobile-oriented sign-recognition toolkit. This page shows what was actually executed and measured in this build.</p>
<div class="warn" style="margin-top:28px"><b>Read this first.</b> Every number below comes from <b>synthetic hand landmarks</b>. It shows the software pipeline works. It does <b>not</b> show that any Indian Sign Language sign is recognised correctly. That requires native-signer data and validation.</div></div></div>
<section id="results"><div class="wrap"><div class="num">02 · RESULTS</div><h2>Measured in this build</h2><div class="grid">
<div class="card"><div class="big">{s['acc_mean']*100:.1f}%</div><div class="lab">Static handshapes, unseen signers<br>mean of 5 splits (min {s['acc_min']*100:.1f}%)</div></div>
<div class="card"><div class="big">{d['accuracy']*100:.0f}%</div><div class="lab">Dynamic gestures (DTW)<br>{d['n_test']} unseen-signer sequences</div></div>
<div class="card"><div class="big">{lat['mean_ms']:.2f} ms</div><div class="lab">Classify one frame, desktop CPU<br>p95 {lat['p95_ms']:.2f} ms · not a phone</div></div>
<div class="card"><div class="big">{ntests}</div><div class="lab">Unit tests passing</div></div></div>
<p style="color:var(--cd-muted)">Synthetic handshapes are deliberately easy to separate, so high accuracy here is expected. The noise sweep shows how quickly it degrades when landmarks get jittery.</p>
<div class="grid" style="margin-top:20px"><div><img alt="Confusion matrix" src="{imgs['confusion']}"></div><div><img alt="Noise sweep" src="{imgs['noise']}"></div></div>
<p style="margin-top:20px"><img alt="Architecture" src="{imgs['architecture']}"></p></div></section>
<section id="stream"><div class="wrap"><div class="num">03 · STREAM DEMO</div><h2>Frame stream to text</h2>
<p style="color:var(--cd-platinum)">{st['frames']} synthetic frames from a signer unseen in training: open, gap, fist, gap, two-fingers, gap, claw (not in lexicon).</p>
<pre>{html.escape(chr(10).join(st['log']))}
TEXT    : {html.escape(st['text'])}
SKIPPED : {html.escape(str(st['skipped']))}</pre><p style="color:var(--cd-muted)">The trailing * marks unvalidated entries; strict mode (default for releases) would refuse them.</p></div></section>
<section id="v2"><div class="wrap"><div class="num">04 · VERSION 0.2</div><h2>Stronger, with evidence</h2><div class="grid">
<div class="card"><div class="big">0 → {v2['stress']['dropout']['robust']*100:.0f}%</div><div class="lab">Accuracy when 4 landmarks drop out<br>baseline vs robust</div></div>
<div class="card"><div class="big">{o['max_abs_prob_diff']:.0e}</div><div class="lab">ONNX vs sklearn max probability difference<br>{o['bytes']//1000} KB model, run in onnxruntime</div></div>
<div class="card"><div class="big">{sp['gesture_query']['fast_dtw_resampled_20']['ms_per_query']:.0f} ms</div><div class="lab">Gesture query, was 268 ms in v0.1<br>desktop CPU</div></div>
<div class="card"><div class="big">{v2['vocab32']['n_classes']}</div><div class="lab">Placeholder classes, {v2['vocab32']['mlp']*100:.1f}% (still synthetic-easy)</div></div></div>
<p style="margin-top:20px"><img alt="Stress test" src="{imgs['stress']}"></p><p><img alt="Ablation" src="{imgs['ablation']}"></p>
<p style="color:var(--cd-muted)">The face and two-hand charts are true by construction: the synthetic labels depend on those cues. They test the feature code, not ISL grammar. An unlabeled left/right flip is not fixed by the robust model ({v2['stress']['flip_unlabeled']['robust']*100:.0f}%); use the tracker's handedness label, which restores {v2['stress']['flip_with_handedness']['robust']*100:.1f}%.</p></div></section>
<section id="status"><div class="wrap"><div class="num">05 · STATUS</div><h2>What is and is not verified</h2><table>
<tr><th>COMPONENT</th><th>STATUS</th><th>EVIDENCE</th></tr>
<tr><td>Landmark normalisation and features</td><td class="v">VERIFIED</td><td>Invariance unit tests</td></tr>
<tr><td>Static classifier, rejection, save/load</td><td class="v">VERIFIED (synthetic)</td><td>Signer-independent tests</td></tr>
<tr><td>Dynamic gestures (DTW)</td><td class="v">VERIFIED (synthetic)</td><td>Unseen-signer tests</td></tr>
<tr><td>Consent / licence / validation gates</td><td class="v">VERIFIED</td><td>Manifest and lexicon tests</td></tr>
<tr><td>Robust repair, fast DTW, face/pose/two-hand features, ONNX export</td><td class="v">VERIFIED (synthetic)</td><td>Unit tests + onnxruntime parity</td></tr>\n<tr><td>MediaPipe live detection</td><td class="p">NOT VERIFIED</td><td>Adapter guards tested; model file unavailable offline</td></tr>
<tr><td>Real ISL recognition</td><td class="n">NOT STARTED</td><td>Needs consented native-signer data</td></tr>
<tr><td>Android / on-device inference</td><td class="n">NOT STARTED</td><td>Planned, Phase 6</td></tr></table></div></section>
<footer>CLOUD DYNASTY · BEYOND BOUNDARIES. BEYOND TIME.</footer></body></html>"""
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(page)
