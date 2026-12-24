"""Conservative post-processor for prefiltered, single-channel Adaptive blocks.

Conditional on detected event boundaries, the side being tested contributes no
sample to the proposed waveform, donor regression or predictor. It only scores
a fixed candidate. This is predictive evidence, not identification of a source.
"""
from dataclasses import dataclass
from functools import lru_cache
from collections import Counter
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .adaptive import adaptive_clean
from .core import _predictor
from .detect import location_scale
from .estimate import taper
from .refine import intervals

PROFILE = "bp0.5-40"
MIN_SCORE = 0.0  # additional bilateral and CV gates precede the score (see calibration)


@dataclass(frozen=True)
class _Event:
    peak: int
    start: int
    end: int
    group: int
    width: float
    area: float
    kernel: np.ndarray


@lru_cache(8)
def _bank(fs):
    """Unit-peak, asymmetric, raised-cosine blinks in the resampled domain."""
    radius = round(5 * fs)
    t = np.arange(-radius, radius + 1) / fs
    widths = np.array([(l, r) for l in (.075, .105, .145, .20, .27)
                       for r in (.10, .14, .19, .25, .33, .43)])
    phase = t / np.where(t < 0, widths[:, :1], widths[:, 1:])
    latent = .5 * (1 + np.cos(np.pi * np.clip(phase, -1., 1.)))
    areas = latent.sum(1) / fs
    sos = butter(4, [.5, 40.], fs=fs, btype="bandpass", output="sos")
    resp = sosfiltfilt(sos, latent, axis=1) / areas[:, None]
    resp.flags.writeable = False
    return widths, resp


def _fit_core(x, e, group, fs, sigma):
    p, a, b = e["peak"], e["start"], e["end"]
    # Use raw observed core only. Adaptive estimates may depend on both sides.
    u, v = max(a, p - round(.21 * fs)), min(b, p + round(.25 * fs) + 1)
    if min(p-u, v-p-1) < round(.055 * fs):
        return None
    widths, bank = _bank(fs)
    center = bank.shape[1] // 2
    h = bank[:, center + u-p:center + v-p]
    h = h - h.mean(1, keepdims=True)
    z = x[u:v] - np.mean(x[u:v])
    power = z @ z
    if not power > len(z) * sigma**2:
        return None
    proj = h @ z
    coef = proj / np.sum(h*h, axis=1)
    j = int(np.argmax(proj * coef))
    if coef[j] * proj[j] < .72 * power:
        return None
    left, right = widths[j]
    return _Event(p, min(u, p-round(left*fs)), max(v, p+round(right*fs)+1),
                  group, float(left+right), float(coef[j]), bank[j])


def _means(x, n):
    return x.reshape(-1, n).mean(axis=1)


def _covariance(data, valid, predict, bins, n, guard, sigma):
    """Prediction error on background pseudo-gaps, with diagonal loading."""
    size = n * bins
    samples = []
    for a, b in intervals(valid):
        for i in range(a, b-size+1, size):
            l, r = max(0, i-guard), min(len(data), i+size+guard)
            m = predict(l, r)
            if m is not None:
                err = data[i:i+size] - m[i-l:i-l+size]
                samples.append(_means(np.clip(err, -4*sigma, 4*sigma), n))
    if len(samples) < 5:
        return None
    cov = np.cov(np.stack(samples), rowvar=False)
    cov = .5 * (cov + cov[::-1, ::-1])  # both sides use outward time order
    return cov + np.eye(bins) * (.10 * sigma**2)


def _regress(h, y, groups, common=True):
    """h and y have one row per peer, columns are aligned time bins."""
    def fit(x, z):
        mx, mz = (x.mean(0), z.mean(0)) if common else (0., np.zeros(x.shape[1]))
        dev = x - mx
        den = np.sum(dev * dev)
        if den <= np.finfo(float).tiny:
            return 0., np.zeros(x.shape[1])
        slope = float(np.clip(np.sum(dev * (z - mz)) / den, 0., 1.))
        return slope, mz - slope * mx

    beta, intercept = fit(h, y)
    if beta < .2:
        return None
    baseline, model, slopes = 0., 0., []
    for group in np.unique(groups):
        test = groups == group
        train = ~test
        slope, offset = fit(h[train], y[train])
        slopes.append(slope)
        baseline += np.sum((y[test] - (y[train].mean(0) if common else 0.))**2)
        model += np.sum((y[test] - offset - slope*h[test])**2)
    if baseline <= 0 or model >= .95 * baseline or min(slopes) < .25 * beta:
        return None
    return beta, intercept, float(1 - model/baseline)


def _proposal(i, rows, start, common=True):
    # Shape and side geometry only from the held-out event.
    event, _, _, h, _, _ = rows[i]
    peers = [v for v in rows if v[0].group != event.group and
             v[0].area * event.area > 0 and .60 <= v[0].width / event.width <= 1/.60]
    # No partial observations: fit over a common set of complete time bins.
    for first in range(start, h.shape[1]-1):
        pool = [v for v in peers if v[-1] <= first]
        if len({v[0].group for v in pool}) >= 4:
            break
    else:
        return None, "few_peers"
    areas = np.array([abs(v[0].area) for v in pool])
    if (np.std(areas) < .15 * areas.mean() or abs(event.area) > 1.5 * areas.max()
            or abs(event.area) < .5 * areas.min()):
        return None, "area_support"
    design = np.stack([v[3][:, first:] for v in pool])
    responses = np.stack([v[4][:, first:] for v in pool])
    # Forward-backward filtering predicts two lobes. A post-blink neural
    # response alone must not provide the evidence for a filtered artifact.
    ratio = np.sum(responses * design, axis=2) / np.sum(design**2, axis=2)
    if np.min(np.median(ratio, axis=0)) < .30:
        return None, "asymmetric_peers"
    design = design.reshape(len(pool), -1)
    responses = responses.reshape(len(pool), -1)
    result = _regress(design, responses, np.array([v[0].group for v in pool]), common)
    if result is None:
        return None, "peer_prediction"
    beta, offset, improvement = result
    return (first, beta, offset.reshape(2, -1), improvement, len(pool)), None


def _extend_protected(x, y, diag, fs, profile, *, threshold=MIN_SCORE, common=True):
    if profile not in (PROFILE, "unknown"):
        raise ValueError("filter_profile must be 'unknown' or 'bp0.5-40'")
    out = y.copy()
    records, counts = [], Counter()
    original = diag["write_intervals"]
    allowed = np.zeros(len(x), bool)
    for a, b in original:
        allowed[a:b] = True

    def finish(reason):
        if not np.isfinite(out).all():
            raise FloatingPointError("Nonfinite protected output")
        return out, dict(diag, base_write_intervals=original, write_intervals=intervals(allowed),
                         protected_events=records, protected_reasons=dict(counts),
                         protected_status=reason, filter_profile=profile)

    if profile == "unknown":
        return finish("unknown_filter")
    if not diag.get("adaptive") or len(diag["events"]) < 5 or fs not in (200., 256.):
        return finish("insufficient_events_or_rate")

    radius, guard = round(.60*fs), round(.10*fs)
    bins, n = 5, round(.08*fs)
    valid = np.ones(len(x), bool)
    events = sorted(diag["events"] + diag["skipped"], key=lambda e: e["peak"])
    # Connected components of buffered event supports. Retain skipped detections
    # as exclusions as well. Never donate across a shared component.
    groups, last, group = {}, -1, -1
    for e in events:
        p = e["peak"]
        a = max(0, min(p-radius, e["start"]) - guard)
        b = min(len(x), max(p+radius+1, e["end"]) + guard)
        valid[a:b] = False
        if a >= last:
            group += 1
        last = max(last, b)
        groups[p] = group
    if group < 4 or valid.sum() < 2 * fs:
        return finish("insufficient_groups_or_context")
    mu, sigma = location_scale(x[valid], max(float(np.ptp(x[valid]))*1e-10, np.finfo(float).tiny**.5))
    data = x - mu
    predict = _predictor(data, valid, sigma, fs)
    if predict is None:
        return finish("constant_context")
    cov = _covariance(data, valid, predict, bins, n, guard, sigma)
    if cov is None:
        return finish("insufficient_covariance")
    rows, starts = [], []
    accepted = {e["peak"] for e in diag["events"]}
    for j, e in enumerate(events):
        p = e["peak"]
        if p not in accepted:
            continue
        est = _fit_core(x, e, groups[p], fs, sigma)
        if est is None:
            counts["core_fit"] += 1
            continue
        l, r = p-radius-guard, p+radius+guard+1
        if l < 0 or r > len(x):
            counts["edge"] += 1
            continue
        pred = predict(l, r)
        if pred is None:
            counts["context"] += 1
            continue
        if ((j and events[j-1]["end"] >= p-radius) or
                (j+1 < len(events) and events[j+1]["start"] <= p+radius) or
                (j and p-events[j-1]["peak"] <= 2*radius) or
                (j+1 < len(events) and events[j+1]["peak"]-p <= 2*radius)):
            counts["neighbour"] += 1
            continue
        distances = np.arange(radius-bins*n+1, radius+1)
        delta = np.stack((-distances, distances))
        idx = p+delta
        # The raw samples beyond the fitted latent pulse are valid for peer
        # estimation even when Adaptive picked a long correction window.
        # Actual writes remain strictly outside the whole Adaptive window.
        boundary = max(est.end-p, p-est.start+1)
        first = int(np.searchsorted(distances[::n], boundary))
        if first >= bins-1:
            counts["short_side"] += 1
            continue
        shape = est.area * est.kernel[len(est.kernel)//2 + delta]
        observed = (data[idx]-pred[idx-l]).reshape(2, bins, n).mean(2)
        rows.append((est, idx, shape, shape.reshape(2, bins, n).mean(2), observed, first))
        starts.append([max(first, int(np.searchsorted(distances[::n], v)))
                       for v in (p-e["start"]+1, e["end"]-p)])

    for i, (est, indices, shapes, _, responses, _) in enumerate(rows):
        for k, side in enumerate((-1, 1)):
            start = starts[i][k]
            if start >= bins-1:
                counts["short_side"] += 1
                continue
            idx, shape, observed = indices[k], shapes[k], responses[k]
            result, why = _proposal(i, rows, start, common)
            if why:
                counts[why] += 1
                continue
            first, beta, offsets, improvement, size = result
            offset = offsets[k]
            use = idx[first*n:]
            cor = beta * shape[first*n:] * taper(len(use), min(.8, .12*fs/len(use)))
            # The identical linear binning is applied to the tapered correction.
            c = _means(cor, n)
            z = observed[first:] - offset
            wc = np.linalg.solve(cov[first:, first:], c)
            score = float(wc @ (2*z-c))
            if not np.isfinite(score) or score <= threshold:
                counts["score"] += 1
                continue
            a, b = int(use.min()), int(use.max())+1
            if allowed[use].any():
                raise RuntimeError("Protected side crossed an existing support")
            out[use[1:-1]] = y[use[1:-1]] - cor[1:-1]
            allowed[use[1:-1]] = True
            records.append(dict(peak=est.peak, side=side, start=a, end=b, area=est.area,
                                gain=beta, peers=size, cv_gain=improvement, score=score,
                                intercept_rms=float(np.sqrt(np.mean(offset**2)))))
    return finish("accepted" if records else "no_supported_side")


def protected_clean(x, fs=200., *, filter_profile="unknown", strict_validated_fs=False):
    """Return signal and diagnostics. No EEG filtering is performed on input.

    Set filter_profile='bp0.5-40' only for a known order-4, forward-backward
    Butterworth bandpass at the supplied rate applied after mixing. The default
    preserves Adaptive exactly. The additional support may extend to +/-600 ms.
    """
    base, d = adaptive_clean(x, fs, strict_validated_fs=strict_validated_fs)
    return _extend_protected(np.asarray(x, float), base, d, float(fs), filter_profile)
