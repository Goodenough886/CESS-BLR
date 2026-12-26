"""Confidence-adaptive correction on the frozen strict-local fit."""
from functools import partial

from cess_blr.strict_local import streaming_clean
from .controller import (
    blockwise_events_and_clean,
    confidence_adaptive_clean,
    confidence_adaptive_overlap_add,
    confidence_adaptive_variants,
    measure_event_features,
)

overlap_add_ca_clean = confidence_adaptive_overlap_add
streaming_ca_clean = partial(streaming_clean, fn=confidence_adaptive_clean)

__all__ = [
    "confidence_adaptive_clean",
    "confidence_adaptive_variants",
    "measure_event_features",
    "overlap_add_ca_clean",
    "streaming_ca_clean",
    "confidence_adaptive_overlap_add",
    "blockwise_events_and_clean",
]
