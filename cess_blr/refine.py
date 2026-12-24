"""Within-support spectral/apex refinements and short-window rescue for offline CESS-BLR."""
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from .detect import location_scale, lowpass
from .estimate import taper


def intervals(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def slow_stats(y, fs, hz=5.0):
    v = lowpass(y, fs, 12.0)
    v -= np.median(v)
    lo = lowpass(v, fs, hz)
    noise = location_scale(v - lo, np.finfo(float).tiny ** 0.5)[1]
    q = np.clip(v, -3 * noise, 3 * noise)
    k = round(0.05 * fs)
    rho = float((q[k:] @ q[:-k]) / max(q @ q, np.finfo(float).tiny))
    return lo, noise, rho


def spectral(x, y, d, fs, *, weight=1.0, min_hz=4.0, upper=12.0, soft=2.0, shrink=0.75, component=0):
    """Restore attenuated 6-12 Hz neural rhythm power strictly inside detected event windows."""
    if not d["events"]:
        return y
    bg = np.ones(len(x), bool)
    for r in d["events"]:
        bg[r["start"]:r["end"]] = False
    if bg.sum() < fs * 0.45:
        return y
    z = np.where(bg, x - np.median(x[bg]), 0.0)
    spec = abs(np.fft.rfft(z)) ** 2 / bg.sum()
    freq = np.fft.rfftfreq(len(z), 1 / fs)
    smooth = uniform_filter1d(spec, max(1, round(soft * len(z) / fs)))
    out = y.copy()
    for r in d["events"]:
        a, b = r["start"], r["end"]
        corr = x[a:b] - y[a:b]
        n = 2 * len(corr)
        f = np.fft.rfftfreq(n, 1 / fs)
        p = np.interp(f, freq, smooth) * len(corr)
        v = np.fft.rfft(corr, n)
        w = np.clip((f - min_hz) / 2, 0, 1) * np.clip((upper + 1 - f) / 1.0, 0, 1)
        den = weight * p + abs(v) ** 2
        h = weight * p / np.maximum(den, np.finfo(float).tiny)
        if component == 1:
            h = np.minimum(1.0, weight * p / np.maximum(abs(v) ** 2, np.finfo(float).tiny))
        back = np.fft.irfft(v * w * h, n)[:len(corr)] * taper(len(corr), 0.24)
        out[a + 1:b - 1] += shrink * back[1:-1]
    return out


def inner(x, y, d, fs, *, hz=6.0, gain=0.5, confidence=3.0, power=1.0, begin=0.0):
    """Suppress residual <5 Hz apex under-subtraction strictly inside high-SNR event cores."""
    if not d["events"]:
        return y
    a = x - y
    sigma = d["sigma_bg_lf"]
    lf = lowpass(y, fs, hz)
    lf -= np.median(lf)
    q = np.maximum(uniform_filter1d(a * a, max(3, round(0.06 * fs))), 0.0)
    out = y.copy()
    for e in d["events"]:
        i, j = e["start"], e["end"]
        scale = q[i:j] / np.maximum(q[i:j] + (confidence * sigma) ** 2, 1e-30)
        step = lf[i:j] * taper(j - i, 0.24) * scale ** power
        if begin > 0:
            step -= lowpass(step, fs, begin)
        out[i + 1:j - 1] -= gain * step[1:-1]
    return out


def brief(x, y, d, fs, *, threshold=4.4, z_min=2.6, minimum=0.05, hz=5.0, strength=0.9,
          stop=3.6, strong=0.33, contrast=0.0, persistent=1.0, smooth=False, half_width=0.045):
    """Short-window (0.9-3.0 s) single-event contrast veto and asymmetric pulse rescue."""
    if len(x) > fs * 3 or len(x) < fs * 0.9:
        return y, dict(active=False, bounds=[])
    lo, noise, rho = slow_stats(x, fs, hz)
    fast = lowpass(x, fs, 12)
    fast -= np.median(fast)
    sd = location_scale(fast, np.finfo(float).tiny ** 0.5)[1]
    p = abs(lo).argmax()
    ratio = abs(lo[p]) / noise
    z = abs(lo[p]) / sd
    diag = dict(rho=rho, ratio=float(ratio), z=float(z), active=False, bounds=[])
    over = rho > strong and ratio > threshold
    if contrast and abs(lo[p]) < contrast * np.std(x - fast):
        if d["processed_count"]:
            diag.update(veto=True)
        return x.copy(), diag
    if d["processed_count"]:
        if ratio < stop or (z < z_min and not over):
            diag.update(veto=True)
            return x.copy(), diag
        return y, diag
    if (z < z_min or rho < minimum or ratio < threshold) and not over:
        return y, diag
    if (p < 0.075 * fs or p > len(x) - 0.075 * fs) and not over:
        return y, diag
    level = abs(lo) / noise
    trigger = 1.35 * persistent if over else max(2.0, ratio * 0.42)
    q = np.clip((level - trigger) / 1.5, 0.0, 1.0)
    w = max(1, round(fs * half_width))
    gate = uniform_filter1d(maximum_filter1d(q, 2 * w + 1), 2 * w + 1)
    gate[gate < 1e-7] = 0
    window = np.minimum(1, np.minimum(np.arange(len(x)), np.arange(len(x))[::-1]) / max(1, round(0.06 * fs)))
    correction = lo * strength * gate * window
    if smooth:
        soft = uniform_filter1d(maximum_filter1d(np.minimum(gate * 5.0, 1.0), 2 * w + 1), 2 * w + 1)
        soft[soft < 1e-7] = 0.0
        correction = lowpass(correction, fs, 12.0) * soft * window
    diag.update(active=True, bounds=intervals(abs(correction) > 0))
    return x - correction, diag


def bounded(y, fs, *, hz=5.0, min_z=3.0, rho_min=0.25, ceil=5.5, gain=0.8, width=0.095, rel=0.8, smooth=False):
    """Unbounded off-event slow-component subtraction (retained ONLY for negative ablation)."""
    lo, sigma, rho = slow_stats(y, fs, hz)
    noise = location_scale(lo, np.finfo(float).tiny ** 0.5)[1]
    z = abs(lo)
    if rho < rho_min or max(z) < max(ceil * sigma, min_z * noise):
        return y, dict(active=False, rho=rho, bounds=[])
    peak = np.maximum(ceil * sigma, min_z * noise)
    threshold = max(ceil * rel * sigma, min_z * rel * noise)
    w = max(1, round(width * fs / 2))
    scale = np.clip((z - threshold) / max(peak - threshold, 1e-20), 0.0, 1.0)
    gate = uniform_filter1d(maximum_filter1d(scale, 2 * w + 1), 2 * w + 1)
    gate[gate < 1e-7] = 0
    correction = lowpass(lo, fs, 12.0) * gain * gate
    if smooth:
        soft = uniform_filter1d(maximum_filter1d(np.minimum(gate * 5.0, 1.0), 2 * w + 1), 2 * w + 1)
        soft[soft < 1e-7] = 0.0
        correction = lowpass(correction, fs, 12.0) * soft
    correction *= np.minimum(1, np.minimum(np.arange(len(y)), np.arange(len(y))[::-1]) / max(1, round(0.06 * fs)))
    return y - correction, dict(active=True, rho=rho, bounds=intervals(abs(correction) > 0))


def revise(x, y, d, fs, profile):
    """Apply within-support refinements (and optional ablation profile keys)."""
    info = {"brief": {"active": False, "bounds": []}, "slow": {"active": False, "bounds": []}}
    if "spectral" in profile:
        y = spectral(x, y, d, fs, **profile["spectral"])
    if "inner" in profile:
        y = inner(x, y, d, fs, **profile["inner"])
    if "brief" in profile:
        y, info["brief"] = brief(x, y, d, fs, **profile["brief"])
    quiet = len(y) - sum(e["end"] - e["start"] for e in d["events"])
    if "extended" in profile and quiet >= 12 * fs:
        y, info["slow"] = bounded(y, fs, **profile["extended"])
    return y, info
