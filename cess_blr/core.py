"""Single-channel CESS-BLR core with local, strictly supported corrections."""
import numpy as np

from .config import CESSConfig
from .detect import detect, location_scale
from .estimate import estimate
from .subspace import aligned, references, regressors


def _predictor(y, valid, sigma, fs, *, with_reliability=False):
    """Linear interpolation of correlated LF background from uncontaminated flanks."""
    z = np.where(valid, np.clip(y, -3 * sigma, 3 * sigma), 0.0)
    fftlen = 2 * len(y)
    autocov = np.fft.irfft(abs(np.fft.rfft(z, fftlen)) ** 2, fftlen)[:len(y)]
    if autocov[0] <= np.finfo(float).tiny:
        return None
    acf = autocov / autocov[0]

    def predict(a, b):
        step = max(1, round(0.02 * fs))
        positions = np.arange(1, 11) * step
        f = np.r_[a - positions, b - 1 + positions]
        f = f[(f >= 0) & (f < len(y))]
        f = f[valid[f]]
        if len(f) < 4:
            return None
        gram = acf[np.abs(f[:, None] - f)]
        gram.flat[::len(f) + 1] += 0.10
        if with_reliability:
            cross = acf[np.abs(np.arange(a, b)[:, None] - f)]
            mapping = np.linalg.solve(gram, cross.T).T
            explained = np.clip(np.sum(cross * mapping, axis=1), 0., 1.)
            return mapping @ z[f], explained
        weights = np.linalg.solve(gram, z[f])
        return acf[np.abs(np.arange(a, b)[:, None] - f)] @ weights

    return predict


def process_epoch(x, cfg=CESSConfig()):
    raw = np.asarray(x)
    if raw.ndim != 1 or len(raw) < 16 or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError("Expected one finite real channel with at least 16 samples")
    x = np.asarray(raw, dtype=float)
    out = raw.copy() if raw.dtype.kind == "f" else x.copy()
    events, diag = [], {"events": [], "skipped": [], "processed_count": 0,
                        "detected_count": 0, "template_active": False}
    if np.ptp(x) == 0:
        return out, diag
    candidates, detection = detect(x, cfg)
    y = detection.pop("centered")
    refs = references(x, candidates, cfg)
    selected = {ref.event for ref in refs}
    for e in candidates:
        if e not in selected:
            diag["skipped"].append({**vars(e), "reason": "similarity"})
    active = cfg.cross_event and len(refs) >= cfg.template_min_events
    rows = aligned(refs, cfg) if active else None
    sigma = detection["sigma_bg"]
    if refs:
        background = np.ones(len(x), bool)
        pad = round(0.10 * cfg.fs)
        for r in refs:
            background[max(0, r.event.start - pad):r.event.end + pad] = False
        if background.sum() >= 0.25 * cfg.fs:
            _, sigma = location_scale(y[background], 0)
    predict = None
    if refs and cfg.flank_prediction:
        valid = np.ones(len(x), bool)
        for ref in refs:
            valid[ref.event.start:ref.event.end] = False
        predict = _predictor(y, valid, sigma, cfg.fs)
    for i, ref in enumerate(refs):
        e = ref.event
        shapes, reg = regressors(ref, rows, i, cfg)
        a, b = e.start, e.end
        correction, info = estimate(
            x[a:b] - detection["center"],
            shapes,
            sigma,
            not active,
            cfg,
            predicted=predict(a, b) if predict else None,
            crest_ratio=e.peak_z / np.sqrt(2 * np.log(len(x))),
        )
        record = {**vars(e), **reg, **info, "wavelet": ref.wavelet, "level": ref.level,
                  "similarity": ref.similarity}
        if not info["accepted"]:
            diag["skipped"].append({**record, "reason": "energy_guard"})
            continue
        out[a + 1:b - 1] = x[a + 1:b - 1] - correction[1:-1]
        events.append(record)
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite CESS-BLR output")
    diag.update(events=events, processed_count=len(events), detected_count=len(candidates),
                detection=detection, qualified_count=len(refs), sigma_bg_lf=sigma,
                template_active=active)
    return out, diag


def clean(x, fs=None, config=None):
    """Return (cleaned vector, diagnostics) for the initial CESS-BLR (20261212) configuration."""
    cfg = config if isinstance(config, CESSConfig) else CESSConfig(**(config or {}))
    return process_epoch(x, cfg if fs is None else cfg.with_updates(fs=float(fs)))
