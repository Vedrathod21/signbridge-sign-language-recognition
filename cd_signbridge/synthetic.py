"""Synthetic hand generator (kinematic model in MediaPipe 21-point layout).

IMPORTANT: handshape/gesture labels here (HS_*, DYN_*) are GENERIC PLACEHOLDERS used to
test software. They are not ISL signs and must never be presented as such.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

# curls: thumb, index, middle, ring, pinky  (0 = extended, 1 = fully curled)
HANDSHAPES = {
    "HS_FIST": (1, 1, 1, 1, 1), "HS_OPEN": (0, 0, 0, 0, 0), "HS_POINT": (1, 0, 1, 1, 1),
    "HS_PEACE": (1, 0, 0, 1, 1), "HS_THUMBS": (0, 1, 1, 1, 1), "HS_PINKY": (1, 1, 1, 1, 0),
    "HS_THREE": (0, 0, 0, 0, 1), "HS_CALL": (0, 1, 1, 1, 0), "HS_CLAW": (0.4, 0.5, 0.5, 0.5, 0.5),
}
DYNAMIC = ("DYN_WAVE", "DYN_CIRCLE", "DYN_SWIPE", "DYN_HOLD")

_MCP = {"index": (-0.28, 0.95, 0.0), "middle": (-0.02, 1.0, 0.0), "ring": (0.22, 0.95, 0.0), "pinky": (0.42, 0.82, 0.0)}
_SPLAY = {"index": -0.10, "middle": -0.02, "ring": 0.06, "pinky": 0.16}
_LENS = {"index": (0.42, 0.26, 0.22), "middle": (0.46, 0.29, 0.23), "ring": (0.42, 0.27, 0.22), "pinky": (0.34, 0.20, 0.19)}
_BENDS = np.radians([65, 75, 45])
_FIRST = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}


def hand_model(curls) -> np.ndarray:
    pts = np.zeros((21, 3))
    for fi, name in enumerate(("index", "middle", "ring", "pinky")):
        i0, pos, th, sp = _FIRST[name], np.array(_MCP[name], float), 0.0, _SPLAY[name]
        pts[i0] = pos
        for k in range(3):
            th += np.clip(curls[fi + 1], 0, 1.2) * _BENDS[k]
            d = np.array([np.sin(sp) * np.cos(th), np.cos(sp) * np.cos(th), np.sin(th)])
            pos = pos + _LENS[name][k] * d
            pts[i0 + 1 + k] = pos
    pos, phi = np.array([-0.15, 0.15, 0.0]), np.radians(120)
    pts[1] = pos
    for k, (ln, bend) in enumerate(zip((0.30, 0.30, 0.25), np.radians([25, 35, 35]))):
        phi -= np.clip(curls[0], 0, 1.2) * bend
        pos = pos + ln * np.array([np.cos(phi), np.sin(phi), 0.15 * np.clip(curls[0], 0, 1.2)])
        pts[2 + k] = pos
    return pts


def _rot(ax, ay, az):
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


@dataclass
class SignerProfile:
    signer_id: str
    scale: float
    rot_z: float
    tilt: tuple
    curl_bias: np.ndarray
    curl_noise: float
    jitter: float
    amp: float


def make_signer(rng: np.random.Generator, signer_id: str, jitter_scale: float = 1.0) -> SignerProfile:
    return SignerProfile(signer_id, rng.uniform(0.10, 0.20), np.radians(rng.uniform(-25, 25)),
                         tuple(np.radians(rng.uniform(-14, 14, 2))), rng.normal(0, 0.05, 5),
                         rng.uniform(0.04, 0.10), 0.008 * jitter_scale, rng.uniform(0.8, 1.2))


def render_hand(curls, prof: SignerProfile, rng, pos=(0.5, 0.6)) -> np.ndarray:
    c = np.clip(np.asarray(curls, float) + prof.curl_bias + rng.normal(0, prof.curl_noise, 5), 0, 1.15)
    m = hand_model(c)
    m = m @ _rot(prof.tilt[0], prof.tilt[1], prof.rot_z).T
    out = np.asarray(pos + (0.0,)) + prof.scale * m
    return out + rng.normal(0, prof.jitter, out.shape)


def binary_handshapes():
    """All 32 extended/curled combinations of the five digits (large-vocabulary stress set)."""
    import itertools
    return {"B" + "".join(map(str, c)): tuple(c) for c in itertools.product((0, 1), repeat=5)}


def static_dataset(n_signers=12, per_class=20, seed=0, jitter_scale=1.0, handshapes=None):
    handshapes = handshapes or HANDSHAPES
    rng = np.random.default_rng(seed)
    L, y, g = [], [], []
    for s in range(n_signers):
        prof = make_signer(rng, f"S{s:02d}", jitter_scale)
        for label, curls in handshapes.items():
            for _ in range(per_class):
                pos = (rng.uniform(0.3, 0.7), rng.uniform(0.4, 0.8))
                L.append(render_hand(curls, prof, rng, pos)); y.append(label); g.append(prof.signer_id)
    return np.array(L), np.array(y), np.array(g)


def _trajectory(kind: str, u: np.ndarray, amp: float) -> np.ndarray:
    if kind == "DYN_WAVE":
        return np.c_[amp * np.sin(4 * np.pi * u), 0.1 * amp * u]
    if kind == "DYN_CIRCLE":
        return np.c_[amp * (np.cos(2 * np.pi * u) - 1), amp * np.sin(2 * np.pi * u)]
    if kind == "DYN_SWIPE":
        return np.c_[0 * u, 2 * amp * u]
    return np.zeros((len(u), 2))


def dynamic_dataset(n_signers=10, per_class=10, seed=0, jitter_scale=1.0):
    rng = np.random.default_rng(seed)
    seqs, y, g = [], [], []
    for s in range(n_signers):
        prof = make_signer(rng, f"D{s:02d}", jitter_scale)
        for kind in DYNAMIC:
            for _ in range(per_class):
                T = int(rng.integers(24, 41))
                u = np.linspace(0, 1, T) ** rng.uniform(0.8, 1.25)       # speed variation
                traj = _trajectory(kind, u, prof.amp) * prof.scale * 2.5   # in hand-size units
                p0 = np.array([rng.uniform(0.35, 0.65), rng.uniform(0.4, 0.7)])
                frames = [render_hand(HANDSHAPES["HS_OPEN"], prof, rng, tuple(np.clip(p0 + t, 0, 1))) for t in traj]
                seqs.append(np.array(frames)); y.append(kind); g.append(prof.signer_id)
    return seqs, np.array(y), np.array(g)
