"""Ridge regression with an unpenalized nuisance baseline and local flank background preservation."""
from functools import lru_cache

import numpy as np
from scipy.fft import dst, idst
from scipy.ndimage import uniform_filter1d
from scipy.signal.windows import tukey

from .detect import lowpass


@lru_cache(256)
def taper(n, alpha):
    window = tukey(n, alpha)
    window[[0, -1]] = 0
    return window


def project(artifact, cfg, sigma=0.0):
    w = taper(len(artifact), cfg.taper_alpha)
    correction = artifact * w
    if cfg.local_noise_scale and sigma > 0:
        energy = uniform_filter1d(artifact ** 2, max(3, round(cfg.fs * 0.06)), mode="nearest")
        energy = np.maximum(energy, 0)
        correction *= energy / np.maximum(energy + cfg.local_noise_scale * sigma ** 2, np.finfo(float).tiny)
    if cfg.spectral_shrinkage and sigma > 0 and len(artifact) > 3:
        z = dst(correction[1:-1], type=1, norm="ortho")
        floor = cfg.spectral_shrinkage * sigma ** 2 * cfg.fs / (2 * cfg.lowpass_hz)
        z *= z * z / np.maximum(z * z + floor, np.finfo(float).tiny)
        correction[1:-1] = idst(z, type=1, norm="ortho")
    if cfg.correction_lowpass_hz is not None:
        n = 2 * len(artifact)
        spec = np.fft.rfft(correction, n)
        spec[np.fft.rfftfreq(n, 1 / cfg.fs) > cfg.correction_lowpass_hz] = 0
        correction = np.fft.irfft(spec, n)[:len(artifact)] * w
    correction[[0, -1]] = 0.0
    return correction


def estimate(segment, shapes, sigma, fallback, cfg, *, crest_ratio=1.0, predicted=None):
    filtered = lowpass(np.column_stack([segment, shapes]), cfg.fs, cfg.fit_lowpass_hz)
    d, r = filtered[:, 0], filtered[:, 1:]
    m = shapes.shape[1]
    mu = cfg.ridge * np.sum(r * r) / m
    if not fallback:
        mu *= cfg.pooled_ridge_multiplier
        if cfg.ridge_noise_scale > 0:
            power = np.mean((d - d.mean()) ** 2)
            mu *= np.clip(cfg.ridge_noise_scale * sigma ** 2 /
                          max(power, np.finfo(float).tiny), 0.1, 2.0)
    if cfg.nuisance_trend:
        r = np.column_stack([r, np.ones(len(d)), np.linspace(-1, 1, len(d))])
    gram = r.T @ r
    diag = np.arange(m)
    gram[diag, diag] += mu
    if mu > 0:
        beta = np.linalg.solve(gram, r.T @ d)
    else:
        beta = np.linalg.lstsq(r, d, rcond=None)[0]
    gain = 1.0
    if fallback and cfg.wiener:
        gain = max(0.0, 1.0 - cfg.kappa_wiener * sigma ** 2 / (np.mean(d * d) + 1e-12))
    confidence = 1.0
    if fallback and cfg.confidence_ramp:
        confidence = float(np.clip((crest_ratio - 1) / (cfg.full_confidence_ratio - 1), 0, 1))
    artifact = shapes @ beta[:m]
    if predicted is not None:
        artifact -= cfg.flank_prediction * predicted
    correction = project(artifact * (gain * confidence), cfg, sigma)
    ok = not cfg.guard or (2 * d @ correction > correction @ correction)
    return correction, dict(gain=float(gain * confidence), wiener_gain=float(gain),
                            confidence=confidence, mu=float(mu), accepted=bool(ok))
