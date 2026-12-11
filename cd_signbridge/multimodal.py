"""Non-manual and two-hand features: face (MediaPipe 478-pt mesh indices), upper-body pose
(33-pt layout) and two-hand combination. ISL meaning depends on more than the dominant hand.

Synthetic generators below are test fixtures, not linguistic models of ISL grammar."""
from __future__ import annotations
import numpy as np
from .landmarks import hand_features, FEATURE_DIM, validate_landmarks

# MediaPipe face-mesh indices used
F_IOD = (33, 263); F_LIP = (13, 14); F_MOUTH = (61, 291)
F_LTOP, F_LBOT, F_RTOP, F_RBOT = 159, 145, 386, 374; F_LBROW, F_RBROW = 105, 334
# MediaPipe pose indices
P_NOSE, P_LSH, P_RSH, P_LEL, P_REL, P_LWR, P_RWR = 0, 11, 12, 13, 14, 15, 16
FACE_DIM, POSE_DIM, TWO_HAND_DIM = 7, 8, 2 * FEATURE_DIM + 2 + 4


def face_features(face) -> np.ndarray:
    """7 scale/roll-normalised non-manual cues: mouth open, mouth width, left/right brow raise,
    left/right eye openness, head roll (rad). Needs the 478x3 mesh (only listed indices are read)."""
    f = np.asarray(face, float)
    need = [*F_IOD, *F_LIP, *F_MOUTH, F_LTOP, F_LBOT, F_RTOP, F_RBOT, F_LBROW, F_RBROW]
    if f.ndim != 2 or f.shape[0] < 478 or not np.all(np.isfinite(f[need])):
        raise ValueError("face mesh invalid or missing required landmarks")
    iod = np.linalg.norm(f[F_IOD[1], :2] - f[F_IOD[0], :2])
    if iod < 1e-6:
        raise ValueError("degenerate face")
    d = lambda a, b: np.linalg.norm(f[a, :2] - f[b, :2]) / iod
    roll = np.arctan2(f[F_IOD[1], 1] - f[F_IOD[0], 1], f[F_IOD[1], 0] - f[F_IOD[0], 0])
    return np.array([d(*F_LIP), d(*F_MOUTH), d(F_LBROW, F_LTOP), d(F_RBROW, F_RTOP), d(F_LTOP, F_LBOT), d(F_RTOP, F_RBOT), roll])


def pose_features(pose) -> np.ndarray:
    """8 cues from the 33-pt pose: wrists relative to shoulder-centre (x,y) / shoulder width,
    elbow angles, wrist height vs nose. Invariant to body position and camera distance."""
    p = np.asarray(pose, float)
    need = [P_NOSE, P_LSH, P_RSH, P_LEL, P_REL, P_LWR, P_RWR]
    if p.ndim != 2 or p.shape[0] < 33 or not np.all(np.isfinite(p[need])):
        raise ValueError("pose invalid or missing required landmarks")
    c = (p[P_LSH, :2] + p[P_RSH, :2]) / 2; w = np.linalg.norm(p[P_LSH, :2] - p[P_RSH, :2])
    if w < 1e-6:
        raise ValueError("degenerate shoulders")
    def ang(a, b, cc):
        v1, v2 = p[a, :2] - p[b, :2], p[cc, :2] - p[b, :2]
        return np.arccos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12), -1, 1))
    lw, rw = (p[P_LWR, :2] - c) / w, (p[P_RWR, :2] - c) / w
    return np.array([*lw, *rw, ang(P_LSH, P_LEL, P_LWR), ang(P_RSH, P_REL, P_RWR),
                     (p[P_LWR, 1] - p[P_NOSE, 1]) / w, (p[P_RWR, 1] - p[P_NOSE, 1]) / w])


def two_hand_features(left=None, right=None) -> np.ndarray:
    """Per-hand 85-d features (zeros if absent) + presence flags + wrist-to-wrist vector/distance."""
    out = np.zeros(TWO_HAND_DIM)
    pres = [left is not None, right is not None]
    if pres[0]:
        out[:FEATURE_DIM] = hand_features(left)
    if pres[1]:
        out[FEATURE_DIM:2 * FEATURE_DIM] = hand_features(right)
    out[2 * FEATURE_DIM:2 * FEATURE_DIM + 2] = pres
    if all(pres):
        l, r = validate_landmarks(left), validate_landmarks(right)
        s = (np.linalg.norm(l[9] - l[0]) + np.linalg.norm(r[9] - r[0])) / 2
        v = (r[0] - l[0]) / s
        out[-4:] = [v[0], v[1], v[2], np.linalg.norm(v)]
    return out


# ---------- synthetic fixtures ----------
EXPRESSIONS = {  # brow, eye, mouth_open, mouth_width
    "neutral": (0.55, 0.28, 0.02, 0.95), "question": (0.95, 0.40, 0.05, 0.95),
    "negation": (0.30, 0.22, 0.02, 0.80), "wh_open": (0.65, 0.34, 0.22, 0.90)}


def render_face(expr, rng, roll=0.0, center=(0.5, 0.35), size=0.25) -> np.ndarray:
    brow, eye, mo, mw = np.array(EXPRESSIONS[expr]) * (1 + rng.normal(0, 0.06, 4))
    f = np.zeros((478, 3)); iod = 1.0
    pts = {33: (-0.5, 0), 263: (0.5, 0), F_LTOP: (-0.3, -eye / 2), F_LBOT: (-0.3, eye / 2), F_RTOP: (0.3, -eye / 2),
           F_RBOT: (0.3, eye / 2), F_LBROW: (-0.3, -eye / 2 - brow), F_RBROW: (0.3, -eye / 2 - brow),
           13: (0, 0.9 - mo / 2), 14: (0, 0.9 + mo / 2), 61: (-0.35 * mw, 0.9), 291: (0.35 * mw, 0.9)}
    c, s = np.cos(roll), np.sin(roll)
    for k, (x, y) in pts.items():
        f[k] = [center[0] + size * (c * x - s * y), center[1] + size * (s * x + c * y), 0]
    f += rng.normal(0, 0.002, f.shape) * (f != 0)
    return f


def render_pose(wrist_xy, rng, side="right") -> np.ndarray:
    """Upper body in image coords; dominant wrist placed at wrist_xy, other arm relaxed."""
    p = np.zeros((33, 3)); sh_w = 0.3 * rng.uniform(0.9, 1.1); cx = 0.5 + rng.normal(0, 0.02)
    p[P_NOSE] = [cx, 0.30, 0]; p[P_LSH] = [cx - sh_w / 2, 0.50, 0]; p[P_RSH] = [cx + sh_w / 2, 0.50, 0]
    p[P_LEL] = [cx - sh_w / 2, 0.68, 0]; p[P_REL] = [cx + sh_w / 2, 0.68, 0]
    p[P_LWR] = [cx - sh_w / 2, 0.84, 0]; p[P_RWR] = [cx + sh_w / 2, 0.84, 0]
    wi, ei, si = (P_RWR, P_REL, P_RSH) if side == "right" else (P_LWR, P_LEL, P_LSH)
    p[wi] = [*wrist_xy, 0]; p[ei] = (p[si] + p[wi]) / 2 + [0.03, 0.05, 0]
    return p + rng.normal(0, 0.003, p.shape) * (p != 0)
