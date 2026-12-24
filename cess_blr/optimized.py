"""Selected CESS13 profile (flank background prediction + local tail gate)."""
import numpy as np
from .config import CESSConfig
from .core import process_epoch


def optimized_config(fs=200.0, *, strict_validated_fs=False):
    """Return the CESS13 profile selected on internal and public training sources.

    At 200 and 256 Hz this is fixed_level=3, bitwise identical to CESS_BLR_Revision_20261213.
    For general sampling rates >= 64 Hz (when strict_validated_fs=False), decomposition depth
    scales logarithmically to keep the sym8 approximation cutoff near ~12-16 Hz.
    """
    fs_val = float(fs)
    if strict_validated_fs and fs not in (200, 256):
        raise ValueError("Validated benchmark profile expects 200 or 256 Hz.")
    if not 64.0 <= fs_val <= 2048.0:
        raise ValueError("Sampling rate must lie in [64, 2048] Hz.")
    level = 3 if fs_val in (200.0, 256.0) else int(np.clip(round(np.log2(fs_val / 28.0)), 2, 6))
    return CESSConfig(
        fs=fs_val,
        fixed_level=level,
        template_rank=1,
        width_scales=(0.75, 0.85, 0.925, 1.0, 1.08, 1.18, 1.33),
        pooled_ridge_multiplier=15.0,
        taper_alpha=0.2,
        isolated_envelope_z=3.6,
        isolated_length_adjust=True,
        flank_prediction=0.8,
        local_noise_scale=1.0,
    )


def optimized_clean(x, fs=200.0, *, strict_validated_fs=False):
    """Return cleaned samples and event diagnostics for a single offline block."""
    return process_epoch(x, optimized_config(fs, strict_validated_fs=strict_validated_fs))
