"""Out-of-sample equal-attenuation cross-calibration utilities for single-channel EEG cleaners.

Implements the suppression-strength alignment framework from Section III-B:
  1) Linear output scaling:
       y(g) = x + g * (F(x) - x),   g in [0, 1]
  2) Net artifact projection attenuation on paired mixtures x = s + a:
       q(g) = <a - ((y(g) - x) - (y_clean(g) - s)), a> / ||a||^2 = g * q(1)
  3) Out-of-sample gain calibration on held-in calibration pairs or K-fold CV
     (without accessing clean references at test time), flagging methods whose
     native (g = 1) attenuation saturates >2 percentage points below target.
  4) Continuous natural-EEG median peak-to-peak attenuation curve & crossing solver.
"""
from __future__ import annotations

import numpy as np


def scale_cleaner_output(x: np.ndarray, y_native: np.ndarray, gain: float) -> np.ndarray:
    """Scale native cleaner modification linearly by `gain` in [0, 1]."""
    raw = np.asarray(x, dtype=float)
    yn = np.asarray(y_native, dtype=float)
    if raw.shape != yn.shape or raw.ndim != 1:
        raise ValueError("x and y_native must be 1-D arrays of identical shape")
    g = float(gain)
    if not np.isfinite(g) or g < 0.0 or g > 1.0:
        raise ValueError(f"gain must lie in [0, 1], got {gain}")
    if g == 1.0:
        return yn.copy()
    if g == 0.0:
        return raw.copy()
    return raw + g * (yn - raw)


def net_projection_attenuation(
    clean_s: np.ndarray,
    mixed_x: np.ndarray,
    cleaned_mixed: np.ndarray,
    cleaned_clean: np.ndarray | None = None,
) -> float:
    """Compute native (g = 1) net artifact projection attenuation q on x = s + a.

    Subtracts clean-trace background perturbation `(s - F(s))` when `cleaned_clean`
    is provided so background filtering cannot masquerade as ocular attenuation.
    """
    s = np.asarray(clean_s, dtype=float)
    x = np.asarray(mixed_x, dtype=float)
    ym = np.asarray(cleaned_mixed, dtype=float)
    if s.shape != x.shape or x.shape != ym.shape or x.ndim != 1:
        raise ValueError("Expected matched 1-D vectors for clean_s, mixed_x, cleaned_mixed")
    a = x - s
    denom = float(a @ a)
    if denom <= 1e-24:
        return 0.0
    if cleaned_clean is None:
        correction = x - ym
    else:
        yc = np.asarray(cleaned_clean, dtype=float)
        if yc.shape != s.shape:
            raise ValueError("cleaned_clean must have the same shape as clean_s")
        correction = (x - ym) - (s - yc)
    return float((correction @ a) / denom)


def calibrate_equal_attenuation_gain(
    calibration_q: np.ndarray | list[float],
    target: float = 0.80,
    tolerance: float = 0.02,
) -> dict[str, float | str | bool]:
    """Calibrate linear scaling gain `g in [0, 1]` on a calibration cohort.

    Parameters
    ----------
    calibration_q : sequence of float
        Per-record native (g = 1) net projection attenuation fractions on calibration pairs.
    target : float
        Target projection attenuation fraction in (0, 1], e.g. 0.80 for 80%.
    tolerance : float
        Maximum shortfall at g = 1 (default 0.02 = 2 percentage points) still
        considered matched rather than an unmatched native ceiling.
    """
    q_arr = np.asarray(calibration_q, dtype=float)
    if q_arr.ndim != 1 or q_arr.size == 0 or not np.isfinite(q_arr).all():
        raise ValueError("calibration_q must be a non-empty finite 1-D sequence")
    tgt = float(target)
    if not (0.0 < tgt <= 1.0):
        raise ValueError("target must lie in (0, 1]")
    mean_q = float(np.mean(q_arr))
    if mean_q >= tgt:
        gain = float(tgt / mean_q)
        status = "matched"
        saturated = False
    elif mean_q >= tgt - float(tolerance):
        gain = 1.0
        status = "matched"
        saturated = True
    else:
        gain = 1.0
        status = "unmatched_ceiling"
        saturated = True
    return {
        "gain": gain,
        "status": status,
        "saturated": saturated,
        "target": tgt,
        "calibration_native_attenuation": mean_q,
        "calibration_scaled_attenuation": gain * mean_q,
    }


def cross_calibrate_equal_attenuation(
    clean_batch: np.ndarray,
    mixed_batch: np.ndarray,
    cleaned_mixed_batch: np.ndarray,
    cleaned_clean_batch: np.ndarray | None = None,
    *,
    target: float = 0.80,
    n_folds: int = 5,
    tolerance: float = 0.02,
    artifact_eps: float = 1e-9,
) -> dict:
    """Out-of-sample modulo-K cross-calibration across paired mixtures (N, T)."""
    S = np.asarray(clean_batch, dtype=float)
    X = np.asarray(mixed_batch, dtype=float)
    Y = np.asarray(cleaned_mixed_batch, dtype=float)
    if S.ndim != 2 or S.shape != X.shape or X.shape != Y.shape:
        raise ValueError("Expected matched 2-D arrays (n_units, n_samples)")
    n_units = S.shape[0]
    if n_folds < 2 or n_units < n_folds:
        raise ValueError("Require 2 <= n_folds <= n_units")
    Z_clean = None if cleaned_clean_batch is None else np.asarray(cleaned_clean_batch, dtype=float)
    if Z_clean is not None and Z_clean.shape != S.shape:
        raise ValueError("cleaned_clean_batch must match clean_batch shape")

    q_native = np.array([
        net_projection_attenuation(S[i], X[i], Y[i], None if Z_clean is None else Z_clean[i])
        for i in range(n_units)
    ])
    fold_ids = np.arange(n_units) % int(n_folds)
    fold_gains = []
    fold_status = []
    scaled_out = np.empty_like(Y)
    achieved_q = np.empty(n_units, dtype=float)
    off_rrmse = np.empty(n_units, dtype=float)
    whole_rrmse = np.empty(n_units, dtype=float)

    for k in range(int(n_folds)):
        train_mask = fold_ids != k
        test_mask = ~train_mask
        cal = calibrate_equal_attenuation_gain(q_native[train_mask], target=target, tolerance=tolerance)
        g = float(cal["gain"])
        fold_gains.append(g)
        fold_status.append(str(cal["status"]))
        for idx in np.flatnonzero(test_mask):
            yk = scale_cleaner_output(X[idx], Y[idx], g)
            scaled_out[idx] = yk
            achieved_q[idx] = g * q_native[idx]
            err = yk - S[idx]
            whole_rrmse[idx] = float(np.linalg.norm(err) / max(np.linalg.norm(S[idx]), 1e-14))
            outside = np.abs(X[idx] - S[idx]) <= artifact_eps
            if np.any(outside):
                off_rrmse[idx] = float(np.linalg.norm(err[outside]) / max(np.linalg.norm(S[idx][outside]), 1e-14))
            else:
                off_rrmse[idx] = np.nan

    overall_status = "matched" if all(s == "matched" for s in fold_status) else "unmatched_ceiling"
    return {
        "target": float(target),
        "status": overall_status,
        "fold_gains": fold_gains,
        "mean_gain": float(np.mean(fold_gains)),
        "achieved_attenuation_mean": float(np.mean(achieved_q)),
        "off_rrmse_mean": float(np.nanmean(off_rrmse)),
        "whole_rrmse_mean": float(np.mean(whole_rrmse)),
        "per_unit_attenuation": achieved_q,
        "per_unit_off_rrmse": off_rrmse,
        "per_unit_whole_rrmse": whole_rrmse,
        "scaled_outputs": scaled_out,
    }


def natural_peak_attenuation_curve(
    x: np.ndarray,
    y_native: np.ndarray,
    peaks: np.ndarray | list[int],
    fs: float = 200.0,
    *,
    half_window_s: float = 0.25,
    n_grid: int = 201,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate median peak-to-peak attenuation curve over `g in [0, 1]` around reference peaks."""
    raw = np.asarray(x, dtype=float)
    yn = np.asarray(y_native, dtype=float)
    pk = np.asarray(peaks, dtype=int)
    if raw.shape != yn.shape or raw.ndim != 1 or pk.ndim != 1 or pk.size == 0:
        raise ValueError("Expected 1-D x, y_native and non-empty 1-D peak indices")
    hw = max(1, round(float(half_window_s) * float(fs)))
    spans = np.clip(pk[:, None] + np.arange(-hw, hw + 1), 0, len(raw) - 1)
    base = raw[spans]
    diff = (yn - raw)[spans]
    den = float(np.median(np.ptp(base, axis=1)))
    grid = np.linspace(0.0, 1.0, int(n_grid))
    if den <= 1e-14:
        return grid, np.zeros_like(grid)
    vals = []
    for u in np.array_split(grid, min(10, len(grid))):
        seg = base[None, :, :] + u[:, None, None] * diff[None, :, :]
        vals.extend(1.0 - np.median(np.ptp(seg, axis=2), axis=1) / den)
    return grid, np.asarray(vals, dtype=float)


def calibrate_natural_peak_gain(
    grid: np.ndarray,
    curves: np.ndarray,
    target: float = 0.50,
) -> float | None:
    """Solve mean natural peak-to-peak attenuation curve `c(g) = target` by linear interpolation."""
    g_arr = np.asarray(grid, dtype=float)
    c_arr = np.asarray(curves, dtype=float)
    mean_curve = c_arr.mean(axis=0) if c_arr.ndim == 2 else c_arr
    if mean_curve.shape != g_arr.shape:
        raise ValueError("curves and grid shape mismatch")
    hits = np.flatnonzero(mean_curve >= float(target))
    if hits.size == 0:
        return None
    k = int(hits[0])
    if k == 0:
        return 0.0
    c0, c1 = float(mean_curve[k - 1]), float(mean_curve[k])
    g0, g1 = float(g_arr[k - 1]), float(g_arr[k])
    if c1 == c0:
        return g0
    return float(g0 + (g1 - g0) * (float(target) - c0) / (c1 - c0))
