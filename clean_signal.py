"""Command-line entry point for single-channel EEG blink correction."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from cess_blr import (
    adaptive_clean,
    clean,
    confidence_adaptive_clean,
    optimized_clean,
    overlap_add_at_clean,
    overlap_add_ca_clean,
    overlap_add_clean,
    protected_clean,
    streaming_at_clean,
    streaming_clean,
    strict_local_at_clean,
    strict_local_clean,
)
from cess_blr.rebound import rebound_clean


def main():
    parser = argparse.ArgumentParser(description="Clean single-channel EEG (.npy 1-D vector).")
    parser.add_argument("input", type=Path, help="Input .npy file (1-D finite real vector)")
    parser.add_argument("output", type=Path, help="Output .npy file (must differ from input)")
    parser.add_argument("--fs", type=float, required=True, help="Sampling rate in Hz (e.g., 200 or 256)")
    parser.add_argument(
        "--method",
        default="strict-local",
        choices=(
            "strict-local",
            "strict-local-at",
            "confidence-adaptive",
            "confidence-adaptive-ola",
            "overlap-add",
            "overlap-add-at",
            "streaming",
            "streaming-at",
            "adaptive",
            "adaptive-ola",
            "adaptive-stream",
            "protected",
            "protected-ola",
            "rebound",
            "rebound-ola",
            "cess13",
            "cess12",
        ),
        help="Cleaning algorithm variant (default: strict-local)",
    )
    parser.add_argument("--filter-profile", choices=("unknown", "bp0.5-40"), default="unknown",
                        help="Known input preprocessing for protected methods. Unknown keeps Adaptive.")
    args = parser.parse_args()
    if args.filter_profile != "unknown" and not args.method.startswith("protected"):
        parser.error("--filter-profile applies only to protected and protected-ola")
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Output path must differ from input path.")
    x = np.load(args.input)
    fs = float(args.fs)
    if args.method == "strict-local":
        y, _ = strict_local_clean(x, fs)
    elif args.method == "strict-local-at":
        y, _ = strict_local_at_clean(x, fs)
    elif args.method == "confidence-adaptive":
        y, _ = confidence_adaptive_clean(x, fs)
    elif args.method == "confidence-adaptive-ola":
        y = overlap_add_ca_clean(x, fs)
    elif args.method == "overlap-add-at":
        y = overlap_add_at_clean(x, fs)
    elif args.method == "streaming-at":
        y, _ = streaming_at_clean(x, fs)
    elif args.method == "adaptive":
        y, _ = adaptive_clean(x, fs)
    elif args.method == "adaptive-ola":
        y = overlap_add_clean(x, fs, fn=adaptive_clean)
    elif args.method == "adaptive-stream":
        y, _ = streaming_clean(x, fs, fn=adaptive_clean)
    elif args.method in ("protected", "protected-ola"):
        fn = partial(protected_clean, filter_profile=args.filter_profile)
        y = fn(x, fs)[0] if args.method == "protected" else overlap_add_clean(x, fs, fn=fn)
    elif args.method == "rebound":
        y, _ = rebound_clean(x, fs)
    elif args.method == "rebound-ola":
        y = overlap_add_clean(x, fs, fn=rebound_clean)
    elif args.method == "overlap-add":
        y = overlap_add_clean(x, fs)
    elif args.method == "streaming":
        y, _ = streaming_clean(x, fs)
    elif args.method == "cess13":
        y, _ = optimized_clean(x, fs)
    elif args.method == "cess12":
        y, _ = clean(x, fs)
    else:
        raise ValueError(args.method)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, y)


if __name__ == "__main__":
    main()
