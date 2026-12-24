"""Cross-Event Shape Subspace and Band-Limited Ridge Regression (Final Strict-Local Edition)."""
from .config import CESSConfig
from .adaptive import AdaptiveOptions, adaptive_clean
from .protected import protected_clean
from .core import clean, process_epoch
from .optimized import optimized_clean, optimized_config
from .strict_local import (
    apply_profile,
    overlap_add_clean,
    streaming_clean,
    strict_local_clean,
    strict_local_profile,
    unbounded_slow_ablation_profile,
)

__all__ = [
    "AdaptiveOptions",
    "adaptive_clean",
    "protected_clean",
    "CESSConfig",
    "strict_local_clean",
    "strict_local_profile",
    "overlap_add_clean",
    "streaming_clean",
    "optimized_clean",
    "optimized_config",
    "clean",
    "process_epoch",
    "apply_profile",
    "unbounded_slow_ablation_profile",
]
