"""Paired metrics, spectral band-power distortion, and high-frequency leakage."""
import numpy as np
from scipy.signal.windows import hann

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12),
         "beta": (12, 30), "gamma": (30, 40)}


def band_log_power(x, fs):
    x = np.asarray(x, float)
    n = min(len(x), round(4 * fs))
    blocks = np.lib.stride_tricks.sliding_window_view(x, n)[::max(1, n // 2)]
    window = hann(n, sym=False)
    f = np.fft.rfftfreq(n, 1 / fs)
    ffts = np.fft.rfft((blocks - blocks.mean(axis=1, keepdims=True)) * window)
    psd = abs(ffts) ** 2 / (fs * np.sum(window ** 2))
    psd[:, 1:-1] *= 2
    result = {}
    for name, (lo, hi) in BANDS.items():
        grid = np.unique(np.r_[lo, f[(lo < f) & (f < hi)], hi])
        power = np.trapezoid([np.interp(grid, f, row) for row in psd], grid)
        result[name] = float(np.mean(10 * np.log10(power + 1e-12)))
    return result


def dbp(clean, cleaned, fs):
    ref, pred = band_log_power(clean, fs), band_log_power(cleaned, fs)
    result = {"dbp_" + k: abs(ref[k] - pred[k]) for k in BANDS}
    result["dbp_total"] = sum(result.values())
    return result


def paired_metrics(clean, cleaned, fs=200.0):
    clean, cleaned = np.asarray(clean, float), np.asarray(cleaned, float)
    if clean.shape != cleaned.shape or clean.ndim != 1:
        raise ValueError("Expected matched channel vectors")
    rmse = float(np.sqrt(np.mean((cleaned - clean) ** 2)))
    return dict(rmse=rmse, rrmse_t=float(rmse / (np.sqrt(np.mean(clean ** 2)) + 1e-12)),
                **dbp(clean, cleaned, fs))


def hf_energy(correction, fs, cutoff=12.0):
    """Return squared spectral magnitudes above cutoff and total (both sides)."""
    spectrum = np.fft.fft(correction)
    energy = abs(spectrum) ** 2
    return float(energy[abs(np.fft.fftfreq(len(correction), 1 / fs)) > cutoff].sum()), float(energy.sum())
