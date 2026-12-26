"""Cross-Event Shape Subspace and Band-Limited Ridge Regression (Final Strict-Local Edition)."""
from .config import CESSConfig
from .adaptive import AdaptiveOptions, adaptive_clean
from .protected import protected_clean
from .core import clean, process_epoch
from .optimized import optimized_clean, optimized_config
from .strict_local import (
    CausalSlidingBufferCleaner,
    apply_profile,
    overlap_add_clean,
    streaming_clean,
    strict_local_clean,
    strict_local_profile,
    unbounded_slow_ablation_profile,
)
from .equal_attenuation import (
    calibrate_equal_attenuation_gain,
    calibrate_natural_peak_gain,
    cross_calibrate_equal_attenuation,
    natural_peak_attenuation_curve,
    net_projection_attenuation,
    scale_cleaner_output,
)
from cess_blr_at import (
    CausalSlidingBufferATCleaner,
    overlap_add_at_clean,
    streaming_at_clean,
    strict_local_at_clean,
)

_CA_EXPORTS = (
    "confidence_adaptive_clean",
    "confidence_adaptive_variants",
    "measure_event_features",
    "overlap_add_ca_clean",
    "streaming_ca_clean",
)


def __getattr__(name):
    # The controller imports the base estimator. Allow either package to load first.
    if name in _CA_EXPORTS:
        import cess_blr_ca
        return getattr(cess_blr_ca, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    *_CA_EXPORTS,
    "AdaptiveOptions",
    "adaptive_clean",
    "protected_clean",
    "CESSConfig",
    "CausalSlidingBufferCleaner",
    "CausalSlidingBufferATCleaner",
    "strict_local_clean",
    "strict_local_at_clean",
    "strict_local_profile",
    "overlap_add_clean",
    "overlap_add_at_clean",
    "streaming_clean",
    "streaming_at_clean",
    "scale_cleaner_output",
    "net_projection_attenuation",
    "calibrate_equal_attenuation_gain",
    "cross_calibrate_equal_attenuation",
    "natural_peak_attenuation_curve",
    "calibrate_natural_peak_gain",
    "optimized_clean",
    "optimized_config",
    "clean",
    "process_epoch",
    "apply_profile",
    "unbounded_slow_ablation_profile",
]
