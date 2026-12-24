"""Experimental CESS-BLR with conditional background and reliability-weighted tails."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import uniform_filter1d

from .core import _predictor
from .detect import detect, location_scale, lowpass
from .estimate import project
from .optimized import optimized_config
from .refine import intervals, revise
from .strict_local import strict_local_clean, strict_local_profile
from .subspace import references, regressors


@dataclass(frozen=True)
class AdaptiveOptions:
    """Component switches for paired ablations. No training or EOG input."""
    pooled: bool = True
    background: bool = True
    tail: bool = True
    trend: bool = True
    refine: bool = True


def _align(refs, cfg):
    """Missing samples are unknown. A small/ill-defined apex cannot be a donor."""
    half = round(cfg.template_half_s * cfg.fs)
    grid = np.arange(-half, half + 1)
    rows = np.full((len(refs), len(grid)), np.nan)
    for row, ref in zip(rows, refs):
        p = ref.event.peak - ref.event.start
        s = ref.shape
        if abs(s[p]) > .5 * np.max(abs(s)):
            row[:] = np.interp(grid + p, np.arange(len(s)), s / s[p],
                               left=np.nan, right=np.nan)
    return rows


def _consensus(rows, index):
    """Leave the target out of both the donor estimate and its support count."""
    other = np.delete(rows, index, axis=0)
    count = np.isfinite(other).sum(axis=0)
    ok = count >= 2
    if not ok[len(ok) // 2]:
        return None, None
    center = np.zeros(len(count))
    spread = np.zeros(len(count))
    center[ok] = np.nanmedian(other[:, ok], axis=0)
    spread[ok] = 1.4826 * np.nanmedian(abs(other[:, ok] - center[ok]), axis=0)
    trust = np.minimum(count / count.max(), 1.) / (1. + (spread / .20) ** 2)
    trust[~ok] = 0.
    # Fade the template where only a fraction of the donors have data.
    return center * np.sqrt(trust), trust


def _fit(ref, rows, i, segment, sigma, mean, explained, cfg, options):
    template, trust = (None, None) if rows is None else _consensus(rows, i)
    pooled = template is not None
    shapes, info = regressors(ref, rows if pooled else None, i, cfg, template=template)
    e = ref.event
    n, k = shapes.shape
    confidence = np.zeros(n)
    if pooled:
        p = e.peak - e.start
        t = (np.arange(n) - p - info["shift"]) / info["width"]
        confidence = np.interp(t + len(trust) // 2, np.arange(len(trust)), trust,
                               left=0., right=0.)
    filtered = lowpass(np.column_stack((segment - mean, shapes)), cfg.fs, cfg.fit_lowpass_hz)
    d, design = filtered[:, 0], filtered[:, 1:]
    mu = cfg.ridge * np.sum(design ** 2) / k
    ridge = np.full(k, mu)
    if pooled:
        # A large shape discrepancy relative to local noise favours the self fit.
        shared = np.column_stack((design[:, :-1], np.ones(n), np.linspace(-1., 1., n)))
        error = d - shared @ np.linalg.lstsq(shared, d, rcond=None)[0]
        mismatch = float(np.mean(error ** 2) / max(sigma ** 2, np.finfo(float).tiny))
        strength = 1. / (1. + (mismatch / 2.) ** 2)
        ridge[:-1] *= cfg.pooled_ridge_multiplier
        ridge[-1] *= 1. + (2. * cfg.pooled_ridge_multiplier - 1.) * strength
        info.update(mismatch=mismatch, shared_weight=strength)
    r = np.column_stack((design, np.ones(n), np.linspace(-1., 1., n)))
    weight = 1. / (1. - .8 * explained)
    gram = r.T @ (weight[:, None] * r)
    gram[np.arange(k), np.arange(k)] += ridge
    beta = np.linalg.solve(gram, r.T @ (weight * d)) if mu > 0 else np.zeros(k + 2)
    artifact = shapes @ beta[:k]
    if options.trend:
        # Partial recovery of slow residual after conditional background removal.
        # This is a bias/variance compromise, not an identified ocular component.
        artifact += .5 * (r[:, -2:] @ beta[-2:])
    if not pooled:
        artifact *= max(0., 1. - sigma ** 2 / max(float(np.mean(d * d)), np.finfo(float).tiny))
    if options.tail:
        # Protect weak shoulders on either side. Strong secondary activity can survive.
        env = np.maximum(uniform_filter1d(artifact ** 2, max(3, round(.06 * cfg.fs)),
                                         mode="nearest"), 0.)
        phase = np.clip(1. - 4. * env / max(float(env.max()), np.finfo(float).tiny), 0., 1.)
        risk = phase * (1. - confidence) * (1. - explained)
        artifact *= (env + sigma ** 2) / np.maximum(
            env + (1. + 4. * risk) * sigma ** 2, np.finfo(float).tiny)
    correction = project(artifact, cfg, .7 * sigma)
    info.update(mean_support=float(confidence.mean()), flank_r2=float(explained.mean()),
                self_ridge=float(ridge[-1]))
    return correction, info, d


def _safe(d, correction):
    return bool(np.isfinite(correction).all() and 2 * (d @ correction) > correction @ correction)


def adaptive_clean(x, fs=200., *, options=AdaptiveOptions(), strict_validated_fs=False):
    """Return (signal, diagnostics). Retain the validated brief path at <=3 seconds."""
    cfg = optimized_config(fs, strict_validated_fs=strict_validated_fs)
    raw = np.asarray(x)
    if raw.ndim != 1 or len(raw) < 16 or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError("Expected one finite real channel with at least 16 samples")
    x = raw.astype(float, copy=False)
    if len(x) <= cfg.short_window_s * cfg.fs or np.ptp(x) == 0:
        out, diag = strict_local_clean(raw, cfg.fs)
        return out, dict(diag, adaptive=False, fallback="brief_or_constant")
    candidates, detection = detect(x, cfg)
    y = detection.pop("centered")
    refs = references(x, candidates, cfg)
    valid = np.ones(len(x), dtype=bool)
    bg = valid.copy()
    pad = round(.10 * cfg.fs)
    for e in candidates:
        valid[e.start:e.end] = False
        bg[max(0, e.start - pad):e.end + pad] = False
    sigma = detection["sigma_bg"]
    if refs and bg.sum() >= .25 * cfg.fs:
        _, sigma = location_scale(y[bg], sigma * 1e-6)
    predict = None
    if refs and options.background:
        predict = _predictor(y, valid, sigma, cfg.fs, with_reliability=True)
    prepared, moments = [], []
    for ref in refs:
        a, b = ref.event.start, ref.event.end
        prediction = predict(a, b) if predict else None
        m, q = prediction if prediction is not None else (np.zeros(b - a), np.zeros(b - a))
        m = cfg.flank_prediction * m
        # Detrend the predicted background exactly as the SWT reference was detrended.
        prepared.append(replace(ref, shape=ref.shape - (m - np.linspace(m[0], m[-1], len(m)))))
        moments.append((m, q))
    rows = _align(prepared, cfg) if options.pooled and len(refs) >= cfg.template_min_events else None
    selected = {r.event for r in refs}
    skipped = [dict(vars(e), reason="similarity") for e in candidates if e not in selected]
    first = x.copy()
    events, targets = [], []
    for i, ref in enumerate(prepared):
        e = ref.event
        a, b = e.start, e.end
        cor, info, target = _fit(ref, rows, i, x[a:b] - detection["center"], sigma,
                                 *moments[i], cfg, options)
        if not _safe(target, cor):
            skipped.append(dict(vars(e), reason="conditional_energy"))
            continue
        first[a + 1:b - 1] -= cor[1:-1]
        events.append(dict(vars(e), **info, similarity=ref.similarity,
                           wavelet=ref.wavelet, level=ref.level))
        targets.append(target)
    diag = dict(events=events, skipped=skipped, sigma_bg_lf=sigma, detection=detection,
                detected_count=len(candidates), qualified_count=len(refs), adaptive=True,
                processed_count=len(events), initial_processed_count=len(events),
                template_active=any(r["basis"] == "cross_event" for r in events))
    profile = strict_local_profile() if options.refine else {}
    refined, aux = revise(x, first, diag, cfg.fs, profile)
    out = raw.copy() if raw.dtype.kind == "f" else x.copy()
    allowed = np.zeros(len(x), bool)
    for e, target in zip(events, targets):
        a, b = e["start"], e["end"]
        e["rollback"] = not _safe(target, x[a:b] - refined[a:b])
        inside = slice(a + 1, b - 1)
        out[inside] = (first if e["rollback"] else refined)[inside]
        allowed[inside] = True
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite CESS-BLR output")
    return out, dict(diag, refinement=aux, write_intervals=intervals(allowed))
