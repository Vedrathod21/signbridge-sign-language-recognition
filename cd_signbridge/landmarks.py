"""Hand-landmark geometry (MediaPipe 21-point layout) and feature extraction."""
from __future__ import annotations
import itertools
import numpy as np

N_LANDMARKS = 21
TIPS = (4, 8, 12, 16, 20)
FINGERS = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
           "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")


def validate_landmarks(lm) -> np.ndarray:
    arr = np.asarray(lm, dtype=float)
    if arr.shape != (N_LANDMARKS, 3):
        raise ValueError(f"expected landmarks of shape (21, 3), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("landmarks contain NaN or inf")
    return arr


def mirror_left_to_right(lm) -> np.ndarray:
    """Flip x (image-normalised coords in [0,1]) so left hands match right-hand models."""
    arr = validate_landmarks(lm).copy()
    arr[:, 0] = 1.0 - arr[:, 0]
    return arr


def hand_scale(lm) -> float:
    arr = validate_landmarks(lm)
    return float(np.linalg.norm(arr[9] - arr[0]))


def normalize_hand(lm, align: bool = True) -> np.ndarray:
    """Translate wrist to origin, scale by wrist->middle-MCP, optionally rotate in-plane
    so that vector points to +y. align=True removes in-plane palm rotation (a trade-off:
    some signs differ by palm orientation, so keep raw orientation features elsewhere)."""
    p = validate_landmarks(lm).copy()
    p -= p[0]
    s = np.linalg.norm(p[9])
    if s < 1e-6:
        raise ValueError("degenerate hand: wrist and middle MCP coincide")
    p /= s
    if align:
        a = np.arctan2(p[9, 0], p[9, 1])
        c, sn = np.cos(a), np.sin(a)
        x, y = p[:, 0].copy(), p[:, 1].copy()
        p[:, 0] = c * x - sn * y
        p[:, 1] = sn * x + c * y
    return p


def _angle(a, b, c) -> float:
    v1, v2 = a - b, c - b
    d = np.linalg.norm(v1) * np.linalg.norm(v2)
    if d < 1e-9:
        return np.pi
    return float(np.arccos(np.clip(np.dot(v1, v2) / d, -1, 1)))


def joint_angles(p: np.ndarray) -> np.ndarray:
    out = []
    for name in FINGER_ORDER:
        a, b, c, d = FINGERS[name]
        out += [_angle(p[0], p[a], p[b]), _angle(p[a], p[b], p[c]), _angle(p[b], p[c], p[d])]
    return np.array(out)


def curl_proxy(lm) -> np.ndarray:
    """Five values in ~[0,1]: mean joint bend per finger (0 straight, ~1 fully curled)."""
    ang = joint_angles(normalize_hand(lm, align=False)).reshape(5, 3)
    return (np.pi - ang).mean(axis=1) / np.pi


def hand_features(lm, align: bool = True) -> np.ndarray:
    """85-d vector: 60 normalised coords + 10 tip-pair distances + 15 joint angles."""
    p = normalize_hand(lm, align)
    coords = p[1:].ravel()
    tips = p[list(TIPS)]
    dists = [np.linalg.norm(tips[i] - tips[j]) for i, j in itertools.combinations(range(5), 2)]
    return np.concatenate([coords, dists, joint_angles(p)])


FEATURE_DIM = 85
