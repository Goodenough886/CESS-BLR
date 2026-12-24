"""Undecimated approximations and signed, aligned leave-one-event-out bases."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pywt
from scipy.signal import fftconvolve

from .config import MOTHERS
from .detect import Candidate


@dataclass
class Reference:
    event: Candidate
    shape: np.ndarray
    wavelet: str
    level: int
    similarity: float


@lru_cache(128)
def kernel(name, level):
    """Equivalent SWT analysis/synthesis lowpass with all details set to zero."""
    w = pywt.Wavelet(name)
    k = np.ones(1)
    for j in range(level):
        for taps in (w.dec_lo, w.rec_lo):
            up = np.zeros((len(taps) - 1) * 2 ** j + 1)
            up[::2 ** j] = taps
            k = np.convolve(k, up)
    return (k + k[::-1]) / (2 * k.sum())


def local_swt(x, a, b, name, level):
    k = kernel(name, level)
    h = len(k) // 2
    segment = x[max(0, a - h):b + h]
    if a < h or b + h > len(x):
        segment = np.pad(segment, (max(0, h - a), max(0, b + h - len(x))), mode="reflect")
    return np.convolve(segment, k, mode="valid")


def references(x, events, cfg):
    if not events:
        return []
    j0 = cfg.fixed_level or max(1, int(np.floor(np.log2(cfg.fs / (2 * cfg.wavelet_target_hz)))))
    bank = {}
    if cfg.wavelet_mode == "adaptive_22":
        for name in MOTHERS:
            last = min(cfg.max_level, pywt.dwt_max_level(len(x), name))
            for j in ([j0] if cfg.fixed_level else range(j0, last + 1)):
                k = kernel(name, j)
                bank[name, j] = fftconvolve(np.pad(x, len(k) // 2, mode="reflect"), k, "valid")
    result = []
    for event in events:
        a, b = event.start, event.end
        segment = x[a:b]
        u = segment - segment.mean()
        norm = np.linalg.norm(u)
        if norm == 0:
            continue
        options = (((name, j), full[a:b]) for (name, j), full in bank.items())
        if cfg.wavelet_mode == "local_sym8":
            levels = (j0,) if cfg.fixed_level else range(j0, min(5, cfg.max_level) + 1)
            options = (((cfg.wavelet, j), local_swt(x, a, b, cfg.wavelet, j)) for j in levels)
        p, h = event.peak - a, max(4, (b - a) // 4)
        region = slice(max(0, p - h), p + h + 1)
        raw_energy = segment[region] @ segment[region]
        best, chosen = -1.0, None
        for (name, j), approx in options:
            v = approx - approx.mean()
            den = norm * np.linalg.norm(v)
            similarity = min(1.0, float(abs(v @ u) / den)) if den else 0.0
            if similarity < cfg.minimum_similarity:
                continue
            energy = approx[region] @ approx[region]
            ef = min(raw_energy, energy) / max(raw_energy, energy, np.finfo(float).tiny)
            ratio = cfg.fs / (2 ** (j + 1) * cfg.wavelet_target_hz)
            score = similarity * ef * min(ratio, 1 / ratio)
            if score > best:
                best = score
                shape = approx - np.linspace(approx[0], approx[-1], b - a)
                chosen = Reference(event, shape, name, j, similarity)
        if chosen is not None:
            result.append(chosen)
    return result


def aligned(refs, cfg):
    half = round(cfg.template_half_s * cfg.fs)
    grid = np.arange(-half, half + 1)
    rows = []
    for r in refs:
        p = r.event.peak - r.event.start
        amp = r.shape[p]
        if abs(amp) < np.max(abs(r.shape)) * 1e-6:
            amp = r.shape[np.argmax(abs(r.shape))]
        row = np.interp(grid + p, np.arange(len(r.shape)), r.shape, left=0, right=0)
        rows.append(row / amp if amp else row)
    return np.stack(rows)


def _basis(others, rank):
    median = np.median(others, axis=0)
    basis = [median / max(np.linalg.norm(median), 1e-15)]
    if rank > 1:
        _, s, vt = np.linalg.svd(others - median, full_matrices=False)
        for strength, v in zip(s, vt):
            if strength <= 1e-9 * s[0] or len(basis) == rank:
                break
            for row in basis:
                v = v - row * (row @ v)
            if np.linalg.norm(v) > 1e-9:
                basis.append(v / np.linalg.norm(v))
    return np.stack(basis)


@lru_cache(256)
def _warp_grid(length, shifts, widths, half):
    grid = np.arange(-half, half + 1)
    loc = np.arange(-shifts, length + shifts)
    return grid, loc, np.asarray(widths)[:, None]


def regressors(ref, rows, index, cfg, *, template=None):
    shape = ref.shape
    cols = []
    info = {"basis": "self"}
    if rows is not None:
        basis = (_basis(np.delete(rows, index, axis=0), cfg.template_rank)
                 if template is None else template[None, :])
        p = ref.event.peak - ref.event.start
        h = round(cfg.shift_s * cfg.fs)
        grid, loc, widths = _warp_grid(len(shape), h, tuple(cfg.width_scales), rows.shape[1] // 2)
        coordinates = (loc - p) / widths
        lead = np.interp(coordinates, grid, basis[0], left=0, right=0)
        windows = np.lib.stride_tricks.sliding_window_view(lead, len(shape), axis=1)
        centered = windows - windows.mean(axis=2, keepdims=True)
        scores = abs(centered @ (shape - shape.mean())) / np.maximum(
            np.linalg.norm(centered, axis=2), 1e-15)
        i, j = np.unravel_index(scores.argmax(), scores.shape)
        pos = coordinates[i, j:j + len(shape)]
        cols = [np.interp(pos, grid, v, left=0, right=0) for v in basis]
        info.update(basis="cross_event", width=cfg.width_scales[i], shift=int(h - j))
    else:
        cols.append(shape)
    if cfg.derivative_basis:
        cols.append(np.gradient(cols[0]))
    if rows is not None and cfg.include_self_reference:
        cols.append(shape)
    matrix = np.column_stack(cols)
    norms = np.linalg.norm(matrix, axis=0)
    matrix /= np.where(norms > 0, norms, 1)
    if rows is not None and cfg.include_self_reference:
        matrix[:, -1] *= cfg.self_column_scale
    return matrix, info
