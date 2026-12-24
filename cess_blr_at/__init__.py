"""CESS-BLR-AT: Adaptive half-height write-boundary & opposite-polarity tail refinement."""
from functools import partial

from cess_blr.strict_local import CausalSlidingBufferCleaner, overlap_add_clean, streaming_clean
from .clean import clean, clean as strict_local_at_clean

overlap_add_at_clean = partial(overlap_add_clean, fn=strict_local_at_clean)
streaming_at_clean = partial(streaming_clean, fn=strict_local_at_clean)
CausalSlidingBufferATCleaner = partial(CausalSlidingBufferCleaner, fn=strict_local_at_clean)

__all__ = [
    "clean",
    "strict_local_at_clean",
    "overlap_add_at_clean",
    "streaming_at_clean",
    "CausalSlidingBufferATCleaner",
]
