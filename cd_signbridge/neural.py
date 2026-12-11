"""Small neural classifier (MLP) + dependency-free ONNX export, verified against onnxruntime.

The `onnx` package is not required: a minimal protobuf writer below emits a valid ONNX graph
(MatMul/Add/Relu/Softmax) for sklearn's MLPClassifier, with the StandardScaler folded in."""
from __future__ import annotations
import struct
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from .landmarks import hand_features
from .classifier import UNKNOWN


# ----- minimal protobuf encoder -----
def _varint(n: int) -> bytes:
    n &= (1 << 64) - 1; out = bytearray()
    while True:
        b = n & 0x7F; n >>= 7
        if n: out.append(b | 0x80)
        else: out.append(b); return bytes(out)

def _key(field, wt): return _varint((field << 3) | wt)
def _i(field, v): return _key(field, 0) + _varint(v)
def _s(field, v): b = v.encode() if isinstance(v, str) else v; return _key(field, 2) + _varint(len(b)) + b
def _m(field, b): return _key(field, 2) + _varint(len(b)) + b


def _tensor(name, arr):
    arr = np.asarray(arr, dtype="<f4")
    return b"".join(_i(1, d) for d in arr.shape) + _i(2, 1) + _s(8, name) + _s(9, arr.tobytes())

def _node(op, ins, outs, name, attrs=b""):
    return b"".join(_s(1, i) for i in ins) + b"".join(_s(2, o) for o in outs) + _s(3, name) + _s(4, op) + attrs

def _value_info(name, dims):
    shape = b"".join(_m(1, _i(1, d) if isinstance(d, int) else _s(2, d)) for d in dims)
    return _s(1, name) + _m(2, _m(1, _i(1, 1) + _m(2, shape)))


def build_onnx(weights, biases, mean, scale, in_dim, n_classes) -> bytes:
    """MLP (ReLU hidden, softmax out) with input standardisation folded into layer 1."""
    W = [np.asarray(w, float) for w in weights]; B = [np.asarray(b, float) for b in biases]
    W[0] = W[0] / scale[:, None]; B[0] = B[0] - (mean / scale) @ weights[0]
    nodes, inits, cur = [], [], "input"
    for k, (w, b) in enumerate(zip(W, B)):
        inits += [_m(5, _tensor(f"W{k}", w)), _m(5, _tensor(f"b{k}", b))]
        nodes += [_m(1, _node("MatMul", [cur, f"W{k}"], [f"mm{k}"], f"matmul{k}")),
                  _m(1, _node("Add", [f"mm{k}", f"b{k}"], [f"z{k}"], f"add{k}"))]
        cur = f"z{k}"
        if k < len(W) - 1:
            nodes.append(_m(1, _node("Relu", [cur], [f"h{k}"], f"relu{k}"))); cur = f"h{k}"
    sm_attr = _s(1, "axis") + _i(3, 1) + _i(20, 2)
    nodes.append(_m(1, _node("Softmax", [cur], ["probabilities"], "softmax", _m(5, sm_attr))))
    graph = b"".join(nodes) + _s(2, "signbridge_mlp") + b"".join(inits) + \
        _m(11, _value_info("input", ["batch", in_dim])) + _m(12, _value_info("probabilities", ["batch", n_classes]))
    opset = _s(1, "") + _i(2, 13)
    return _i(1, 8) + _s(2, "cd_signbridge") + _m(7, graph) + _m(8, opset)


class MLPSignClassifier:
    def __init__(self, hidden=(128, 64), threshold=0.6, seed=0, align=True):
        self.hidden, self.threshold, self.seed, self.align = hidden, threshold, seed, align
        self.scaler, self.net, self.classes_ = StandardScaler(), None, None

    def _X(self, lms): return np.array([hand_features(l, self.align) for l in lms])

    def fit(self, lms, y):
        X = self.scaler.fit_transform(self._X(lms))
        self.net = MLPClassifier(self.hidden, max_iter=400, random_state=self.seed, early_stopping=False).fit(X, y)
        self.classes_ = list(self.net.classes_); return self

    def predict_proba_features(self, X): return self.net.predict_proba(self.scaler.transform(X))

    def predict_one(self, lm):
        try:
            pr = self.predict_proba_features(self._X([lm]))[0]
        except ValueError:
            return UNKNOWN, 0.0, None
        i = int(np.argmax(pr)); conf = float(pr[i])
        return (self.classes_[i] if conf >= self.threshold else UNKNOWN), conf, self.classes_[i]

    def predict(self, lms): return [self.predict_one(l)[0] for l in lms]

    def export_onnx(self, path):
        data = build_onnx(self.net.coefs_, self.net.intercepts_, self.scaler.mean_, self.scaler.scale_,
                          len(self.scaler.mean_), len(self.classes_))
        open(path, "wb").write(data); return len(data)


class OnnxRunner:
    """Runs the exported model with onnxruntime (what a mobile runtime would do), on 85-d features."""
    def __init__(self, path, classes):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"]); self.classes = list(classes)

    def predict_proba(self, X):
        return self.sess.run(None, {"input": np.asarray(X, dtype=np.float32)})[0]
