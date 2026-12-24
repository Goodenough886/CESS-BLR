"""Offline standalone TCN. NumPy inference, SciPy polyphase I/O as in neural.py."""
from collections import OrderedDict
from fractions import Fraction
import pickle
import zipfile

import numpy as np
from scipy.signal import firwin, resample_poly


class _FloatStorage:
    pass


def _tensor(storage, offset, shape, stride, requires_grad, hooks, *metadata):
    return np.ndarray(shape, dtype="<f4", buffer=storage, offset=4 * offset,
                      strides=tuple(4 * s for s in stride))


class _Reader(pickle.Unpickler):
    def __init__(self, stream, archive, prefix):
        super().__init__(stream)
        self.archive = archive
        self.prefix = prefix

    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "FloatStorage"): _FloatStorage,
            ("torch._utils", "_rebuild_tensor_v2"): _tensor,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unexpected global {module}.{name}")
        return allowed[module, name]

    def persistent_load(self, pid):
        kind, dtype, key, location, count = pid
        if kind != "storage" or dtype is not _FloatStorage or not str(key).isdecimal():
            raise pickle.UnpicklingError("Expected float32 storage")
        blob = self.archive.read(self.prefix + "data/" + str(key))
        if len(blob) != 4 * count:
            raise ValueError("Bad storage length")
        return blob


def load_checkpoint(path):
    with zipfile.ZipFile(path) as z:
        [member] = [p for p in z.namelist() if p.split("/")[-1] == "data.pkl"]
        prefix = member[:-len("data.pkl")]
        if prefix + "byteorder" in z.namelist() and z.read(prefix + "byteorder") != b"little":
            raise ValueError("Expected little endian checkpoint")
        with z.open(member) as stream:
            payload = _Reader(stream, z, prefix).load()
    if payload["hybrid"] or payload["channels"] != 32:
        raise ValueError("Only standalone TCN with 32 channels is supported")
    state = payload["state_dict"]
    expected = {"fir": (1, 1, 65), "stem.weight": (32, 2, 7), "stem.bias": (32,),
                "head.weight": (2, 32, 1), "head.bias": (2,)}
    for j in range(7):
        for op, shape in (("conv", (32, 32, 5)), ("norm", (32,)), ("mix", (32, 32, 1))):
            expected[f"blocks.{j}.{op}.weight"] = shape
            expected[f"blocks.{j}.{op}.bias"] = (32,)
    if set(state) != set(expected) or any(state[k].shape != shape or
                                         not np.isfinite(state[k]).all()
                                         for k, shape in expected.items()):
        raise ValueError("Invalid standalone state dict")
    if not np.array_equal(state["fir"][0, 0], firwin(65, 16, fs=256).astype("f4")):
        raise ValueError("Unexpected FIR buffer")
    return payload


def _silu(x):
    return x / (1 + np.exp(-x))


def _tf32(x):
    bits = np.asarray(x, np.float32).view(np.uint32)
    return ((bits + np.uint32(0x1000)) & np.uint32(0xffffe000)).view(np.float32)


class Denoiser:
    def __init__(self, state, *, tf32_pointwise=False):
        self.state = state
        self.tf32_pointwise = tf32_pointwise

    def _conv(self, name, x, dilation=1):
        w = self.state[name + ".weight"]
        k = w.shape[2]
        if k == 1:
            if self.tf32_pointwise:
                w, x = _tf32(w), _tf32(x)
            result = w[:, :, 0] @ x
        else:
            pad = dilation * (k // 2)
            padded = np.pad(x, ((0, 0), (pad, pad)))
            cols = np.stack([padded[:, t * dilation:t * dilation + x.shape[1]]
                             for t in range(k)], axis=1)
            result = w.reshape(len(w), -1) @ cols.reshape(-1, x.shape[1])
        return result + self.state[name + ".bias"][:, None]

    def forward(self, signal):
        x = np.asarray(signal, dtype=np.float32)
        h = _silu(self._conv("stem", np.stack([x, np.zeros_like(x)])))
        for j in range(7):
            name = f"blocks.{j}."
            v = self._conv(name + "conv", h, 2 ** j).reshape(4, -1)
            v = v - v.mean(axis=1, keepdims=True)
            v /= np.sqrt((v * v).mean(axis=1, keepdims=True) + 1e-5)
            v = v.reshape(h.shape) * self.state[name + "norm.weight"][:, None]
            v += self.state[name + "norm.bias"][:, None]
            h = h + 0.2 * self._conv(name + "mix", _silu(v))
        raw = self._conv("head", h)[1]
        fir = self.state["fir"][0, 0]
        return x - np.correlate(np.pad(raw, 32, mode="reflect"), fir, mode="valid")


class NeuralCleaner:
    def __init__(self, checkpoint, *, tf32_pointwise=False):
        payload = load_checkpoint(checkpoint)
        self.model = Denoiser(payload.pop("state_dict"), tf32_pointwise=tf32_pointwise)
        self.metadata = payload

    def clean(self, x, fs, proposal=None, block_s=10.0):
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or len(x) < 32 or not np.isfinite(x).all() or not 0 < fs < np.inf:
            raise ValueError("Expected a finite signal and positive sampling rate")
        if proposal is not None and (np.shape(proposal) != x.shape or not np.isfinite(proposal).all()):
            raise ValueError("Invalid proposal")
        ratio = Fraction(256 / float(fs)).limit_denominator(10000)
        up, down = ratio.numerator, ratio.denominator
        xx = resample_poly(x, up, down) if fs != 256 else x
        block = int(block_s * 256)
        if min(len(xx), block) < 65:
            raise ValueError("Need at least 65 samples per window at 256 Hz")
        out, weights = np.zeros_like(xx), np.zeros_like(xx)
        for start in range(0, len(xx), block // 2):
            end = min(start + block, len(xx))
            start = min(start, end - 65)
            segment = xx[start:end]
            rms = max(float(np.sqrt(np.mean(segment ** 2))), 1e-8)
            y = self.model.forward(segment / rms)
            w = np.maximum(np.hanning(len(segment)), 1e-3)
            out[start:end] += (segment - y * np.float32(rms)) * w
            weights[start:end] += w
            if end == len(xx):
                break
        correction = out / weights
        if fs != 256:
            correction = resample_poly(correction, down, up)[:len(x)]
        result = x - correction
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite TCN result")
        return result
