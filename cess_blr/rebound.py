"""Research option for recurrent opposite-polarity lobes outside Adaptive's core.

The expanded mask is explicit. Do not use this option when the original blink
support is mandatory. Evidence comes entirely from the current EEG block.
"""
import numpy as np

from .adaptive import adaptive_clean
from .detect import lowpass
from .estimate import taper
from .refine import intervals


def _peer_gain(gains, index):
    """Use other events on the same side. Both their signs and magnitudes matter."""
    others = np.delete(gains, index)
    if len(others) < 4 or np.mean(others > 0) < .75:
        return 0.
    center = np.median(others)
    deviation = 1.4826 * np.median(abs(others - center))
    # Conservative heuristic, not a confidence bound on a population parameter.
    return float(np.clip(center - 1.64 * deviation / np.sqrt(len(others)), 0., 1.))


def _sides(x, y, diag, fs, side, residual):
    events = sorted(diag["events"], key=lambda e: e["peak"])
    radius = round(.6 * fs)
    min_size = round(.15 * fs)
    sigma = diag["sigma_bg_lf"]
    result = []
    for i, e in enumerate(events):
        p, u, v = e["peak"], e["start"], e["end"]
        # Respect original endpoints, neighbour supports, midpoint and block edges.
        if side < 0:
            a, b = max(0, p - radius), min(u, p - round(.10 * fs))
            if i:
                prev = events[i - 1]
                a = max(a, prev["end"], (prev["peak"] + p) // 2 + 1)
        else:
            a, b = max(v, p + round(.10 * fs) + 1), min(len(x), p + radius + 1)
            if i + 1 < len(events):
                nxt = events[i + 1]
                b = min(b, nxt["start"], (p + nxt["peak"]) // 2 + 1)
        if b - a < min_size:
            continue
        area = np.sum(x[u:v] - y[u:v]) / fs
        if abs(area) < .2 * sigma or area * (x[p] - y[p]) <= 0:
            continue
        # First lobe of a 0.5-Hz ideal lowpass impulse response, with opposite sign.
        shape = -area * np.sinc((np.arange(a, b) - p) / fs)
        w = taper(b - a, min(.8, .12 * fs / (b - a)))
        template = w * shape
        energy = template @ template
        if energy <= np.finfo(float).tiny:
            continue
        gain = (residual[a:b] @ template) / energy
        result.append((p, a, b, template, float(gain)))
    return result


def _extend(x, y, diag, fs):
    """Return extended output and separate original/extra support diagnostics."""
    out = y.copy()
    base = diag["write_intervals"]
    allowed = np.zeros(len(x), bool)
    for a, b in base:
        allowed[a:b] = True
    records = []
    notes = dict(base_write_intervals=base, rebound_events=records)
    if not diag.get("adaptive") or len(diag["events"]) < 5:
        return out, dict(diag, **notes)
    residual = lowpass(y.astype(float), fs, 6.)
    residual -= np.median(residual)
    sigma = diag["sigma_bg_lf"]
    for side in (-1, 1):
        rows = _sides(x, y, diag, fs, side, residual)
        gains = np.array([r[-1] for r in rows])
        for j, (peak, a, b, template, observed) in enumerate(rows):
            if observed <= 0:
                continue
            peer = _peer_gain(gains, j)
            correction = min(peer, observed) * template
            if np.linalg.norm(correction) < .35 * sigma * np.sqrt(len(template)):
                continue
            if 2 * (residual[a:b] @ correction) <= correction @ correction:
                continue
            inside = slice(a + 1, b - 1)
            if allowed[inside].any():
                raise RuntimeError("Overlapping rebound and core supports")
            out[inside] = y[inside] - correction[1:-1]
            allowed[inside] = True
            records.append(dict(peak=peak, side=side, start=a, end=b,
                                peers=len(gains) - 1, peer_gain=peer, observed_gain=observed))
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite rebound output")
    return out, dict(diag, **notes, write_intervals=intervals(allowed))


def rebound_clean(x, fs=200., *, strict_validated_fs=False):
    """Adaptive plus an optional local, cross-event supported biphasic correction."""
    y, diag = adaptive_clean(x, fs, strict_validated_fs=strict_validated_fs)
    return _extend(np.asarray(x, float), y, diag, float(fs))
