"""Standalone zero-dataset unit tests for finalized CESS-BLR-AT (adaptive write boundary + opposite-polarity tail)."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

from cess_blr import (
    CausalSlidingBufferATCleaner,
    CausalSlidingBufferCleaner,
    overlap_add_at_clean,
    streaming_at_clean,
    streaming_clean,
    strict_local_at_clean,
    strict_local_clean,
)


class StandaloneATVerification(unittest.TestCase):
    def _synthetic_blink_with_slow_drift(self, fs: float = 200.0, duration_s: float = 30.0, seed: int = 21):
        rng = np.random.default_rng(seed)
        n = int(round(fs * duration_s))
        t = np.arange(n) / fs
        bg = (
            14.0 * np.sin(2 * np.pi * 1.8 * t + 0.4)
            + 9.0 * np.sin(2 * np.pi * 9.8 * t + 0.9)
            + 3.0 * rng.standard_normal(n)
        )
        art = np.zeros(n)
        art_mask = np.zeros(n, dtype=bool)
        for center in (4.0, 9.5, 15.2, 21.0, 26.4):
            u = (t - center) / np.where(t < center, 0.11, 0.20)
            m = np.abs(u) <= 1.0
            art[m] += 190.0 * 0.5 * (1.0 + np.cos(np.pi * u[m]))
            art_mask[m] = True
        return bg, bg + art, art_mask

    def test_at_exact_off_mask_identity_and_reduced_off_blink_reach(self):
        bg, x, art_mask = self._synthetic_blink_with_slow_drift(200.0, 30.0)
        y_core, d_core = strict_local_clean(x, 200.0)
        y_at, d_at = strict_local_at_clean(x, 200.0)

        w_at = np.zeros(len(x), dtype=bool)
        for a, b in d_at["write_intervals"]:
            w_at[a:b] = True
        # Bitwise identity outside admitted AT write intervals
        self.assertTrue(np.array_equal(y_at[~w_at], x[~w_at]))
        # AT never modifies more off-artifact samples than core zero-crossing snap
        mod_core_off = int(np.sum((y_core != x) & (~art_mask)))
        mod_at_off = int(np.sum((y_at != x) & (~art_mask)))
        self.assertLessEqual(mod_at_off, mod_core_off)
        # Strong blink removal preserved
        self.assertLess(np.linalg.norm(y_at - bg), 0.35 * np.linalg.norm(x - bg))

        # Constant vector passthrough
        const = np.full(1600, -3.75)
        yc, dc = strict_local_at_clean(const, 200.0)
        self.assertTrue(np.array_equal(yc, const))
        self.assertEqual(dc["write_intervals"], [])

    def test_at_sign_scale_and_offset_equivariance(self):
        _, x, _ = self._synthetic_blink_with_slow_drift(256.0, 20.0, seed=33)
        y, _ = strict_local_at_clean(x, 256.0)
        y_neg, _ = strict_local_at_clean(-x, 256.0)
        self.assertLess(np.linalg.norm(y_neg + y) / np.linalg.norm(y), 1e-10)
        y_sc, _ = strict_local_at_clean(1.8 * x - 11.0, 256.0)
        ref = 1.8 * y - 11.0
        self.assertLess(np.linalg.norm(y_sc - ref) / np.linalg.norm(ref), 1e-10)

    def test_at_overlap_add_streaming_and_cli(self):
        bg, x, _ = self._synthetic_blink_with_slow_drift(200.0, 60.0, seed=51)
        y_ola = overlap_add_at_clean(x, 200.0, window_s=30.0, overlap_s=4.0)
        y_str, lat = streaming_at_clean(x, 200.0, buffer_s=30.0, hop_s=5.0, lookahead_s=2.0)
        self.assertEqual(y_ola.shape, x.shape)
        self.assertEqual(y_str.shape, x.shape)
        self.assertGreater(len(lat), 5)
        self.assertGreater(float(np.corrcoef(y_ola, y_str)[0, 1]), 0.98)
        self.assertLess(np.linalg.norm(y_str - bg), 0.35 * np.linalg.norm(x - bg))

        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "in.npy"
            out = Path(td) / "out.npy"
            np.save(inp, x[:4000])
            subprocess.run(
                [sys.executable, "-B", str(repo / "clean_signal.py"), str(inp), str(out), "--fs", "200", "--method", "strict-local-at"],
                check=True,
            )
            y_cli = np.load(out)
            y_dir, _ = strict_local_at_clean(x[:4000], 200.0)
            np.testing.assert_array_equal(y_cli, y_dir)

    def test_stateful_causal_sliding_buffer_bitwise_equivalence(self):
        rng = np.random.default_rng(20261222)
        # Test short (<=30 s), exact hop multiple (40 s = 30 s + 2*5 s), and arbitrary (63.7 s) streams
        for duration_s in (20.0, 40.0, 63.7):
            _, x, _ = self._synthetic_blink_with_slow_drift(200.0, duration_s, seed=int(duration_s * 10))
            y_batch_at, _ = streaming_at_clean(x, 200.0, buffer_s=30.0, hop_s=5.0, lookahead_s=2.0)
            y_batch_core, _ = streaming_clean(x, 200.0, buffer_s=30.0, hop_s=5.0, lookahead_s=2.0)

            stream_at = CausalSlidingBufferATCleaner(200.0, buffer_s=30.0, hop_s=5.0, lookahead_s=2.0)
            stream_core = CausalSlidingBufferCleaner(200.0, buffer_s=30.0, hop_s=5.0, lookahead_s=2.0)
            chunks_at, chunks_core = [], []
            idx = 0
            while idx < len(x):
                step = int(rng.integers(1, 777))
                seg = x[idx : idx + step]
                chunks_at.append(stream_at.push(seg))
                chunks_core.append(stream_core.push(seg))
                idx += step
            chunks_at.append(stream_at.flush())
            chunks_core.append(stream_core.flush())

            np.testing.assert_array_equal(np.concatenate(chunks_at), y_batch_at)
            np.testing.assert_array_equal(np.concatenate(chunks_core), y_batch_core)

    def test_at_perturbation_boundary_stability_vs_core(self):
        _, x, _ = self._synthetic_blink_with_slow_drift(200.0, 20.0, seed=77)
        t = np.arange(len(x)) / 200.0
        probe_3hz = np.sin(2 * np.pi * 3.0 * t)
        _, d0_core = strict_local_clean(x, 200.0)
        _, d0_at = strict_local_at_clean(x, 200.0)
        self.assertGreaterEqual(len(d0_at["write_intervals"]), 2)

        def max_endpoint_shift(cleaner_fn, base_intervals):
            max_shift = 0
            for amp in (-4.0, -2.0, 2.0, 4.0):
                _, dp = cleaner_fn(x + amp * probe_3hz, 200.0)
                if len(dp["write_intervals"]) == len(base_intervals):
                    for (a0, b0), (a1, b1) in zip(base_intervals, dp["write_intervals"]):
                        max_shift = max(max_shift, abs(a1 - a0), abs(b1 - b0))
            return max_shift

        shift_core = max_endpoint_shift(strict_local_clean, d0_core["write_intervals"])
        shift_at = max_endpoint_shift(strict_local_at_clean, d0_at["write_intervals"])
        self.assertLessEqual(shift_at, shift_core)


if __name__ == "__main__":
    unittest.main()
