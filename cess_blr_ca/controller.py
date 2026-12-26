"""Frozen event reliability controller for single-channel EEG.

All sample ranges are zero-based and half-open. Inference requires only
the installed CESS-BLR estimator and the input signal.
"""

from dataclasses import replace
from functools import lru_cache
from math import sqrt

import numpy as np

from cess_blr.core import process_epoch
from cess_blr.detect import lowpass
from cess_blr.optimized import optimized_config
from cess_blr.refine import intervals
from cess_blr.strict_local import (
    apply_profile, overlap_add_clean, strict_local_clean, strict_local_profile,
)


GROUPS = ("A0", "NoP2", "P2Only", "Gate", "Gain", "Full", "V2Gate", "V2", "Guard")
_ALIASES = {
    "CESS-BLR": "A0", "CA-Gate-V1": "Gate", "CA-Gain-V1": "Gain",
    "CA-Full-V1": "Full", "CA-Gate-V2": "V2Gate", "CESS-BLR-CA": "Guard",
}


def _method(name):
    key = _ALIASES.get(name, name)
    if key not in GROUPS:
        raise ValueError(f"Unknown controller {name!r}")
    return key


def _vector(x):
    raw = np.asarray(x)
    if raw.ndim != 1 or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError("Expected a finite real 1-D vector")
    return raw.astype(np.float64, copy=False)


def _energy_safe(raw):
    """Prevent overflow of squared FFT magnitudes for extreme float64 inputs."""
    peak = np.max(abs(raw), initial=0.)
    if peak <= np.sqrt(np.finfo(float).max) / max(1, len(raw)):
        return raw, 0
    exponent = int(np.frexp(peak)[1])
    return np.ldexp(raw, -exponent), exponent


def _restore_units(raw, scaled, out, exponent):
    if not exponent:
        return out
    changed = out != scaled
    result = raw.copy()
    # Only a changed value outside the representable range can saturate.
    limit = np.ldexp(np.finfo(float).max, -exponent)
    result[changed] = np.ldexp(np.clip(out[changed], -limit, limit), exponent)
    return result


def _unit(a):
    z = a - a.mean(axis=-1, keepdims=True)
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-18)


@lru_cache(maxsize=16)
def _templates(fs):
    """Peak-centered sampling grid and twenty centered unit-norm templates."""
    half_win = round(0.30 * fs)
    grid = np.arange(-half_win, half_win + 1)
    widths = [ms * fs / 1000.0 for ms in (30., 45., 60., 80., 105.)]
    bank = _unit(np.array([
        np.exp(-0.5 * (grid / np.where(grid < 0, w, w * r)) ** 2)
        for w in widths for r in (0.75, 1., 1.4, 1.8)
    ]))
    grid.flags.writeable = bank.flags.writeable = False
    return grid, bank


def _shape_r2(side, minimum):
    below = np.flatnonzero(side <= 0.12 * side[0])
    n = max(minimum, int(below[0]) + 1 if len(below) else len(side))
    a = side[:n]
    return max(0., float(-_unit(a) @ _unit(np.arange(len(a))))) ** 2


def _half(side):
    below = np.flatnonzero(side < side[0] * 0.5)
    return int(below[0]) if len(below) else len(side)


def measure_event_features(x, diag, fs=200.0):
    """Measure every fitted event, in the order supplied by the base cleaner.

    Both passes exclude all candidate windows from the local background.
    Only non-edge first-pass events may act as leave-one-out references.
    Width and duration are in ms. The original arithmetic order is retained.
    """
    events = diag["events"]
    if not events:
        return []
    fs = float(fs)
    x = _vector(x)
    grid, bank = _templates(fs)
    half_win = len(grid) // 2
    edge_len = max(4, round(0.08 * fs))
    bg_win, min_bg = round(2.0 * fs), round(0.50 * fs)
    min_side = max(5, round(0.025 * fs))
    ms = 1000.0 / fs
    z = lowpass(x, fs, 12.)
    z -= np.median(z)
    eps = max(1.e-14, 1.e-10 * np.max(abs(z)))
    sigma = max(eps, diag.get("sigma_bg_lf", np.median(abs(z)) / .67449))
    keep = np.ones(len(z), bool)
    for e in events:
        p = e["peak"]
        keep[max(0, p - half_win):p + half_win + 1] = False

    features, waves = [], []
    for e in events:
        p = e["peak"]
        q = np.clip(grid + p, 0, len(z) - 1)
        sign = 1. if z[p] >= 0 else -1.
        u = z[q] * sign
        left, right = np.median(u[:edge_len]), np.median(u[-edge_len:])
        wave = u - np.linspace(left, right, len(grid))
        win = slice(max(0, p - bg_win), p + bg_win + 1)
        bg = z[win][keep[win]]
        mad = np.median(abs(bg - np.median(bg))) / .67448975 if len(bg) > min_bg else sigma
        sd = np.clip(mad, .70 * sigma, 3 * sigma)
        mag = max(wave[half_win], eps)
        a, b = wave[half_win::-1], wave[half_win:]
        wav = _unit(wave)
        waves.append(wav)
        features.append(dict(
            peak=int(p), start=int(e["start"]), end=int(e["end"]),
            pass2=int(e["source"] == "pass2"), z=float(e["peak_z"]),
            env=float(e["envelope_z"]), swt=float(e["similarity"]),
            edge=int(p < half_win or p + half_win >= len(z)), sign=int(sign),
            loc=mag / sd, bar=mag / sigma, slope=abs(left - right) / mag,
            noise=sd / sigma, neg=max(0., -wave.min() / mag),
            gauss=float(max(bank @ wav)), rise=_shape_r2(a, min_side),
            fall=_shape_r2(b, min_side), width=(_half(a) + _half(b) - 1) * ms,
            duration=(e["end"] - e["start"]) * ms, hf=np.std(x[q] - sign * u) / mag,
        ))
    for i, f in enumerate(features):
        refs = [waves[j] for j, g in enumerate(features)
                if j != i and not g["pass2"] and g["sign"] == f["sign"] and not g["edge"]]
        f["refs"] = len(refs)
        f["loo"] = float(waves[i] @ _unit(np.median(refs, axis=0))) if refs else 0.
        f["votes"] = sum(int(other @ waves[i] >= .80) for other in refs)
    return features


def _ramp(x, lo, hi):
    return max(0., min(1., (x - lo) / (hi - lo)))


def _assess(f):
    a = .60 * _ramp(f["loc"], 3, 8) + .40 * _ramp(f["z"], 3, 8)
    b = .60 * (1 - _ramp(f["slope"], .12, .60)) + .40 * (1 - _ramp(f["noise"], 1., 1.8))
    w = _ramp(f["width"], 45, 85) * (1 - _ramp(f["width"], 185, 270))
    m = .60 * _ramp(f["gauss"], .81, .98) + .40 * _ramp(sqrt(f["rise"] * f["fall"]), .65, .97)
    v = f["votes"]
    c = .60 * _ramp(f["loo"], .68, .94) + .40 * min(1., v / 3) if f["refs"] else .5
    q = .30 * a + .20 * b + .15 * w + .20 * m + .15 * c
    if f["edge"]:
        q *= .70
    route = "keep"
    if f["pass2"]:
        if v < 2 or f["loo"] < .76:
            route = "weak_consensus"
        elif q < .58:
            route = "low_rescue_score"
    elif q < .43:
        route = "low_seed_score"
    g = .25 + .75 * _ramp(q, .43, .80)
    if f["pass2"]:
        g = min(g, .85)
    return dict(amplitude=a, baseline=b, temporal=w, shape_score=m, consensus=c,
                score=q, decision=route, gain_if_kept=g, factor=g if route == "keep" else 0.)


def _guard_action(r):
    # Polarity veto is deliberately restricted to rescues for the primary policy.
    if r["pass2"]:
        if r["status2"] != "keep":
            return "review_" + r["status2"], 0.
        return "partial_rescue", .25 + .25 * _ramp(r["score"], .65, .90)
    if r["score"] < .43:
        return "review_low_seed", 0.
    action = "full_seed" if r["score"] >= .58 else "partial_seed"
    return action, .50 + .50 * _ramp(r["score"], .43, .58)


def score_and_route(features):
    """Return new rows with archived V1, V2 and Guard fields and all gains.

    NoP2 is a different fit. Its unit gain applies only to its own candidates.
    The high-score pool for V2 is formed before applying any gate.
    """
    rows = [dict(f, **_assess(f)) for f in features]
    for i, r in enumerate(rows):
        pool = [t for j, t in enumerate(rows)
                if j != i and not t["pass2"] and not t["edge"] and t["score"] >= .70]
        same = [t["z"] for t in pool if t["sign"] == r["sign"]]
        opposite = len(pool) - len(same)
        frac = r["z"] / float(np.median(same)) if same else 0.
        route = "keep"
        if opposite >= 2 and opposite >= .8 * len(pool):
            route = "polarity_conflict"
        elif r["pass2"]:
            if len(same) < 2:
                route = "few_reliable_seeds"
            elif r["votes"] < 2 or r["loo"] < .88:
                route = "low_agreement"
            elif frac < .25 or r["score"] < .65:
                route = "weak_evidence"
        elif r["score"] < .43:
            route = "low_seed_score"
        g = .25 + .75 * _ramp(r["score"], .43, .68)
        if r["pass2"]:
            g = min(.85, g)
        r.update(trusted=len(pool), consistent=len(same), relative_height=frac,
                 status2=route, gain2=g if route == "keep" else 0.)
        r["action"], r["guard_gain"] = _guard_action(r)
        r["gains"] = dict(
            A0=1., NoP2=float(not r["pass2"]),
            P2Only=float(not r["pass2"] or r["decision"] == "keep"),
            Gate=float(r["decision"] == "keep"), Gain=r["gain_if_kept"], Full=r["factor"],
            V2Gate=float(route == "keep"), V2=r["gain2"], Guard=r["guard_gain"],
        )
    return rows


def _fit(raw, fs, no_p2=False, strict=False):
    # The base API needs at least 16 samples. Even an empty tail is safe.
    if len(raw) < 16:
        optimized_config(fs, strict_validated_fs=strict)  # validate fs
        return raw.copy(), dict(events=[], skipped=[], processed_count=0,
                                detected_count=0, template_active=False, write_intervals=[]), None
    if no_p2 and len(raw) > 3 * fs:
        cfg = replace(optimized_config(fs, strict_validated_fs=strict), second_pass=False)
        y, d = apply_profile(raw, fs, process_epoch(raw, cfg), strict_local_profile())
    else:
        y, d = strict_local_clean(raw, fs, strict_validated_fs=strict)
    rows = None if len(raw) <= 3 * fs else score_and_route(measure_event_features(raw, d, fs))
    return y, d, rows


def _mask(n, bounds):
    mask = np.zeros(n, dtype=bool)
    for a, b in bounds:
        mask[a:b] = True
    return mask


def _check(out, raw, allowed):
    if not np.isfinite(out).all() or not np.array_equal(out[~allowed], raw[~allowed]):
        raise AssertionError("Nonfinite output or a write outside the permitted support")


def _render(original, raw, exponent, fit, method):
    y, base, rows = fit
    support = _mask(len(raw), base["write_intervals"])
    bypass = rows is None
    direct = bypass or method in ("A0", "NoP2")
    allowed = support if direct else np.zeros(len(raw), dtype=bool)
    out = y.copy() if direct else raw.copy()
    events, audit = [], []
    if bypass:
        rows = [dict(peak=e["peak"], start=e["start"], end=e["end"],
                     pass2=int(e["source"] == "pass2"), score=None) for e in base["events"]]
    for e, row in zip(base["events"], rows, strict=True):
        gain = 1. if bypass else row["gains"][method]
        if bypass:
            action = "bypass"
        elif method == "Guard":
            action = row["action"]
        elif gain == 0.:
            action = row["status2"] if method in ("V2", "V2Gate") else row["decision"]
        else:
            action = "keep" if gain == 1. else "partial"
        control = dict(confidence_score=row["score"], control_gain=gain,
                       control_action=action, rejection_reason=action if gain == 0. else None)
        record = dict(row, source=e["source"], **control)
        if not bypass:
            record["gains"] = row["gains"].copy()
        audit.append(record)
        if gain == 0.:
            continue
        if not direct:
            sl = slice(e["start"] + 1, e["end"] - 1)
            if allowed[sl].any() or not support[sl].all():
                raise AssertionError("Overlapping events or a write beyond base support")
            allowed[sl] = True
            # Avoid the roundoff of x + (y - x) when the gain is exactly one.
            out[sl] = y[sl] if gain == 1. else raw[sl] + gain * (y[sl] - raw[sl])
        events.append(dict(e, rank_score=row["score"], action=action, **control))
    out = _restore_units(original, raw, out, exponent)
    _check(out, original, allowed)
    diag = dict(base, controller=method, controller_bypassed=bypass, events=events,
                audit=audit, base_processed_count=base["processed_count"],
                processed_count=len(events), write_intervals=intervals(allowed),
                base_write_intervals=list(base["write_intervals"]))
    if bypass:
        diag["bypass_reason"] = "below_16_samples" if len(raw) < 16 else "short_block"
    if exponent:
        diag["analysis_scale_exponent"] = exponent
    return out, diag


def confidence_adaptive_clean(x, fs=200.0, *, method="CESS-BLR-CA", strict_validated_fs=False):
    """Return (float64 waveform, diagnostics) for one independent block.

    'audit' describes all inputs to the controller, including deferrals.
    Earlier estimator rejections remain in 'skipped'. Through 3 s, retain
    the complete frozen short-window output and report no confidence score.
    The base estimator supports 64–2048 Hz, or only 200/256 Hz in strict mode.
    """
    original, fs, key = _vector(x), float(fs), _method(method)
    raw, exponent = _energy_safe(original)
    fit = _fit(raw, fs, no_p2=key == "NoP2", strict=strict_validated_fs)
    return _render(original, raw, exponent, fit, key)


class _Variants(dict):
    """Keep iteration over the nine distinct arms, allowing lookup by alias."""

    def __missing__(self, key):
        if key in _ALIASES:
            return self[_ALIASES[key]]
        raise KeyError(key)


def confidence_adaptive_variants(x, fs=200.0):
    """Return all nine (waveform, diagnostics) pairs in archived GROUPS order."""
    original, fs = _vector(x), float(fs)
    raw, exponent = _energy_safe(original)
    base = _fit(raw, fs)
    no_p2 = _fit(raw, fs, no_p2=True) if len(raw) > 3 * fs else base
    return _Variants((key, _render(original, raw, exponent, no_p2 if key == "NoP2" else base, key))
                     for key in GROUPS)


def confidence_adaptive_overlap_add(x, fs=200.0, *, window_s=30.0, overlap_s=4.0,
                                    method="CESS-BLR-CA"):
    """Return a waveform using the frozen positive-weight touched-sample rule.

    The base overlap_add_clean restores out[~touched] = raw[~touched] after
    blending. A sample is touched only by a changed, positive-weight window.
    Overlapping local decisions are not unique recording-level events.
    """
    raw, fs, key = _vector(x), float(fs), _method(method)
    optimized_config(fs)
    win, ov = round(window_s * fs), round(overlap_s * fs)
    if win < 16 or not 0 <= ov < win:
        raise ValueError("Require at least 16 samples and 0 <= overlap < window")
    if len(raw) < 16:
        return raw.copy()

    def clean_block(segment, rate):
        return confidence_adaptive_clean(segment, rate, method=key)

    scaled, exponent = _energy_safe(raw)
    out = overlap_add_clean(scaled, fs, window_s=window_s, overlap_s=overlap_s, fn=clean_block)
    out = _restore_units(raw, scaled, out, exponent)
    if not np.isfinite(out).all():
        raise AssertionError("Nonfinite overlap-add output")
    return out


def blockwise_events_and_clean(x, fs=200.0, *, window_s=30.0, method="CESS-BLR-CA"):
    """Return (waveform, diagnostics) without overlap or padding.

    All event, audit, skipped and interval coordinates refer to the entire
    recording. 'blocks' includes a final incomplete block if one exists.
    No references or fitted coefficients are shared between blocks.
    """
    raw, fs, key = _vector(x), float(fs), _method(method)
    optimized_config(fs)
    win = round(window_s * fs)
    if win < 1:
        raise ValueError("A window must contain at least one sample")
    out = raw.copy()
    diag = dict(controller=key, events=[], audit=[], skipped=[], blocks=[],
                base_processed_count=0, processed_count=0, write_intervals=[],
                base_write_intervals=[], controller_bypassed=False)
    for start in range(0, len(raw), win):
        end = min(start + win, len(raw))
        out[start:end], d = confidence_adaptive_clean(raw[start:end], fs, method=key)
        index = len(diag["blocks"])
        diag["blocks"].append(dict(start=start, end=end, controller_bypassed=d["controller_bypassed"],
                                   base_processed_count=d["base_processed_count"],
                                   processed_count=d["processed_count"]))
        diag["controller_bypassed"] |= d["controller_bypassed"]
        for field in ("base_processed_count", "processed_count"):
            diag[field] += d[field]
        for field in ("events", "audit", "skipped"):
            for event in d[field]:
                shifted = dict(event, block_index=index)
                for name in ("start", "end", "peak"):
                    shifted[name] += start
                diag[field].append(shifted)
        for field in ("write_intervals", "base_write_intervals"):
            diag[field].extend((a + start, b + start) for a, b in d[field])
    _check(out, raw, _mask(len(raw), diag["write_intervals"]))
    return out, diag
