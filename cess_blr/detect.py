"""Polarity-equivariant offline localization with cached zero-phase filter state."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, filtfilt, find_peaks, lfilter, lfilter_zi


@dataclass(frozen=True)
class Candidate:
    start: int
    end: int
    peak: int
    source: str
    peak_z: float
    envelope_z: float


@lru_cache(64)
def _butter(fs, hz):
    return butter(4, hz, fs=fs)


@lru_cache(64)
def _butter_state(fs, hz):
    b, a = _butter(fs, hz)
    zi = lfilter_zi(b, a)
    zi.flags.writeable = False
    return b, a, zi


def lowpass_filtfilt(x, fs, hz):
    """Reference SciPy filtfilt call (used to verify bitwise equivalence)."""
    if hz is None:
        return x
    return filtfilt(*_butter(fs, hz), x, axis=0, padlen=min(len(x) - 1, 15))


def lowpass(x, fs, hz):
    """Bitwise-identical accelerated zero-phase Butterworth filter with cached zi."""
    if hz is None:
        return x
    b, a, zi = _butter_state(fs, hz)
    edge = min(len(x) - 1, 15)
    zi = zi.reshape((-1,) + (1,) * (x.ndim - 1))
    if edge:
        x = np.concatenate(
            (2 * x[:1] - x[1:edge + 1][::-1], x, 2 * x[-1:] - x[-edge - 1:-1][::-1]),
            axis=0,
        )
    forward = lfilter(b, a, x, axis=0, zi=zi * x[:1])[0]
    reverse = lfilter(b, a, forward[::-1], axis=0, zi=zi * forward[-1:])[0][::-1]
    return reverse[edge:-edge] if edge else reverse


def location_scale(y, floor):
    center = np.median(y)
    sigma = np.median(np.abs(y - center)) / 0.6744897501960817
    return float(center), max(float(sigma), floor)


def background(lp, cfg, floor=None):
    if floor is None:
        floor = max(float(np.max(abs(lp))) * 1e-12, np.finfo(float).tiny ** 0.5)
    center, sigma = location_scale(lp, floor)
    if cfg.robust_baseline and len(lp) <= cfg.short_window_s * cfg.fs:
        s = np.sort(lp)
        h = len(s) // 2
        widths = s[h:] - s[:-h]
        indices = np.flatnonzero(widths == widths.min())
        center = float(np.mean((s[indices] + s[indices + h]) / 2))
        sigma = max(float(widths.min()) / 1.349, floor)
        for _ in range(3):
            core = lp[abs(lp - center) <= cfg.clip_sigma * sigma]
            if len(core) < len(lp) // 3:
                break
            center, sigma = location_scale(core, floor)
    return center, sigma


@lru_cache(16)
def _phases(n, count, seed):
    rng = np.random.default_rng(seed)
    phases = np.exp(1j * rng.uniform(0, 2 * np.pi, (count, n // 2 + 1)))
    phases[:, 0] = 1.0
    if n % 2 == 0:
        phases[:, -1] = 1.0
    phases.flags.writeable = False
    return phases


def surrogate_thresholds(y, sigma, win, cfg):
    limit = cfg.surrogate_clip_sigma * sigma
    clipped = np.clip(y, -limit, limit)
    spec = np.abs(np.fft.rfft(clipped - clipped.mean()))
    phase = _phases(len(y), cfg.surrogate_count, cfg.surrogate_seed)
    draws = np.fft.irfft(spec * phase, n=len(y), axis=-1)
    maxima = np.abs(draws).max(axis=1)
    np.square(draws, out=draws)
    uniform_filter1d(draws, size=win, axis=-1, mode="nearest", output=draws)
    e, a = np.quantile([draws.max(axis=1), maxima], cfg.surrogate_quantile, axis=1)
    return float(e), float(a)


def _bounds(y, crossings, peak, sigma, cfg):
    n, fs = len(y), cfg.fs
    left = max(0, peak - round(cfg.max_left_s * fs))
    right = min(n, peak + 1 + round(cfg.max_right_s * fs))
    hold = max(1, round(cfg.quiet_s * fs))
    pad = round(cfg.boundary_pad_s * fs)
    limit = max(cfg.boundary_kappa * sigma, cfg.boundary_fraction * abs(y[peak]))

    def extent(side):
        run = 0
        for i, value in enumerate(side):
            run = run + 1 if abs(value) <= limit else 0
            if run >= hold:
                return min(len(side), i + pad)
        return len(side)

    a = peak - extent(y[left:peak][::-1])
    b = peak + 1 + extent(y[peak + 1:right])
    if cfg.snap_crossings:
        before = crossings[(crossings >= left) & (crossings <= a)]
        after = crossings[(crossings >= b) & (crossings < right)]
        if before.size:
            a = int(before[-1])
        if after.size:
            b = int(after[0]) + 1
    return a, b


def matched_ncc(y, seeds, cfg):
    h = round(cfg.fs * 0.25)
    rows = []
    for event in seeds:
        p = event.peak
        if h <= p < len(y) - h and y[p] != 0:
            amplitude = y[p] if cfg.signed_rescue else abs(y[p])
            rows.append(y[p - h:p + h + 1] / amplitude)
    if len(rows) < cfg.second_pass_min_seeds:
        return np.zeros_like(y)
    t = np.median(rows, axis=0)
    t -= t.mean()
    norm = np.linalg.norm(t)
    if norm == 0:
        return np.zeros_like(y)
    x = np.pad(y, h, mode="reflect")
    sums = np.ones(len(t))
    ss = np.correlate(x * x, sums) - np.correlate(x, sums) ** 2 / len(t)
    score = np.correlate(x, t / norm) / np.sqrt(np.maximum(ss, np.finfo(float).tiny))
    return abs(score) if cfg.signed_rescue else score


def _merge(events, y):
    result = []
    for event in sorted(events, key=lambda e: e.start):
        if result and result[-1].end > event.start:
            old = result.pop()
            best = max((old, event), key=lambda e: abs(y[e.peak]))
            event = Candidate(old.start, max(old.end, event.end), best.peak, best.source,
                              best.peak_z, best.envelope_z)
        result.append(event)
    return result


def _local_transient(event, y, sigma, cfg):
    """Verify isolated events against nearby EEG when the block has enough flanks."""
    a, b, p = event.start, event.end, event.peak
    h = round(cfg.fallback_flank_s * cfg.fs)
    if not h or len(y) <= cfg.short_window_s * cfg.fs:
        return True
    limit = max(cfg.boundary_kappa * sigma, cfg.boundary_fraction * abs(y[p]))
    if (a == 0 and abs(y[0]) > limit) or (b == len(y) and abs(y[-1]) > limit):
        return False
    flanks = np.r_[y[max(0, a - h):a], y[b:b + h]]
    if len(flanks) < h:
        return True
    center, scale = location_scale(flanks, 0.0)
    z = cfg.min_peak_z if event.source == "pass1" else cfg.second_pass_amp_z
    return abs(y[p] - center) >= z * scale


def detect(x, cfg):
    lp = lowpass(x, cfg.fs, cfg.lowpass_hz)
    floor = max(float(np.max(abs(lp))) * 1e-12, np.finfo(float).tiny ** 0.5)
    center, sigma = background(lp, cfg, floor)
    y = lp - center
    win = max(3, round(cfg.energy_window_s * cfg.fs))
    distance = max(1, round(cfg.fs * cfg.min_peak_distance_s))
    refine = max(1, round(cfg.fs * 0.12))
    energy = uniform_filter1d(y * y, size=win, mode="nearest")
    crossings = np.flatnonzero(y[1:] * y[:-1] <= 0) + 1
    e_med, e_sig = location_scale(energy, floor ** 2)
    n_eff = max(2, int(np.ceil(len(energy) / win)))
    univ_e = e_med + e_sig * np.sqrt(2 * np.log(n_eff))
    univ_a = sigma * np.sqrt(2 * np.log(max(len(x), 2)))
    energy_thr, amp_thr = univ_e, univ_a
    sur_e = sur_a = None
    if cfg.surrogate_calibration:
        sur_e, sur_a = surrogate_thresholds(y, sigma, win, cfg)
        energy_thr, amp_thr = max(univ_e, sur_e), max(univ_a, sur_a)
    peaks = find_peaks(energy, height=energy_thr, prominence=e_sig, distance=distance)[0]
    rejected = 0

    def candidate(p, rescue=False):
        nonlocal rejected
        lo = max(0, int(p) - refine)
        peak = lo + int(np.argmax(abs(y[lo:int(p) + refine + 1])))
        z = float(abs(y[peak]) / sigma)
        if abs(y[peak]) < (cfg.second_pass_amp_z * sigma if rescue else amp_thr):
            return None
        a, b = _bounds(y, crossings, peak, sigma, cfg)
        if not cfg.min_duration_s <= (b - a) / cfg.fs <= cfg.max_duration_s:
            return None
        envelope = float(np.sqrt(max(0, energy[peak])) / sigma)
        if cfg.transient_gate and ((not rescue and z < cfg.min_peak_z) or
                                   envelope < cfg.min_envelope_z):
            rejected += 1
            return None
        return Candidate(a, b, peak, "pass2" if rescue else "pass1", z, envelope)

    seeds = _merge([e for p in peaks if (e := candidate(p))], y)
    added = []
    if cfg.second_pass and len(seeds) >= cfg.second_pass_min_seeds:
        score = matched_ncc(y, seeds, cfg)
        for p in find_peaks(score, height=cfg.second_pass_ncc, distance=distance)[0]:
            if any(abs(p - e.peak) < distance or e.start <= p < e.end for e in seeds):
                continue
            event = candidate(p, True)
            if event and all(abs(event.peak - e.peak) >= distance for e in seeds):
                added.append(event)
    events = _merge(seeds + added, y)
    if cfg.transient_gate and len(events) < cfg.template_min_events:
        cutoff = cfg.isolated_envelope_z
        if cfg.isolated_length_adjust:
            cutoff = max(cutoff, float(np.sqrt(2 * np.log(len(x)))))
        kept = [e for e in events if e.envelope_z >= cutoff
                and _local_transient(e, y, sigma, cfg)]
        rejected += len(events) - len(kept)
        events = kept
    return events, dict(
        center=center,
        sigma_bg=sigma,
        centered=y,
        energy_threshold=float(energy_thr),
        amplitude_threshold=float(amp_thr),
        universal_energy_threshold=float(univ_e),
        universal_amplitude_threshold=float(univ_a),
        surrogate_energy_threshold=sur_e,
        surrogate_amplitude_threshold=sur_a,
        pass1=len(seeds),
        pass2=len(added),
        transient_rejections=rejected,
    )
