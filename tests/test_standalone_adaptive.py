"""Dataset-free tests for the experimental CESS-BLR branch."""
import unittest
from unittest.mock import patch

import numpy as np

from cess_blr import (AdaptiveOptions, adaptive_clean, optimized_config, overlap_add_clean,
                      streaming_clean, strict_local_clean)
from cess_blr.adaptive import _align, _consensus
from cess_blr.core import _predictor
from cess_blr.detect import Candidate
from cess_blr.subspace import Reference


def record(fs=200, duration=30):
    t = np.arange(fs * duration) / fs
    rng = np.random.default_rng(246)
    s = 8 * np.sin(2 * np.pi * t * 9) + 5 * rng.standard_normal(t.size)
    x = s.copy()
    for i, center in enumerate(np.arange(2., duration - .5, 5.)):
        z = (t - center) / np.where(t <= center, .14, .28)
        x += (-1) ** i * 90 * (1 + np.cos(np.pi * np.clip(z, -1, 1)))
    return x, s


class AdaptiveTest(unittest.TestCase):
    def test_unchanged_and_brief(self):
        for x in (np.ones(1200), np.zeros(16), record()[0][200:600]):
            a, d = adaptive_clean(x)
            self.assertFalse(d["adaptive"])
            np.testing.assert_array_equal(a, strict_local_clean(x)[0])
        for bad in (np.arange(15), np.ones((12, 2)), np.ones(40, complex),
                    np.r_[np.ones(20), np.nan], np.r_[np.ones(32), np.inf]):
            with self.assertRaises(ValueError):
                adaptive_clean(bad)
        with self.assertRaises(ValueError):
            adaptive_clean(np.ones(256), 128, strict_validated_fs=True)

    def test_support_and_symmetry(self):
        for fs in (200, 256):
            x, s = record(fs)
            saved = x.copy()
            y, diag = adaptive_clean(x, fs)
            self.assertTrue(diag["template_active"])
            self.assertLess(np.linalg.norm(y - s), np.linalg.norm(x - s))
            ok = np.zeros(len(x), bool)
            for e in diag["events"]:
                ok[e["start"] + 1:e["end"] - 1] = True
            self.assertEqual(y[~ok].tobytes(), x[~ok].tobytes())
            np.testing.assert_array_equal(x, saved)
            np.testing.assert_array_equal(y, adaptive_clean(x, fs)[0])
            np.testing.assert_allclose(-2 * y, adaptive_clean(-2 * x, fs)[0], atol=1e-8)
            for dt in (np.float32, np.int16):
                vec = x.astype(dt)
                out, d = adaptive_clean(vec, fs)
                self.assertEqual(out.dtype, np.float32 if dt == np.float32 else np.float64)
                self.assertTrue(np.isfinite(out).all())
                self.assertTrue(d["events"])

    def test_missing_and_loo(self):
        def ref(h):
            e = Candidate(0, 2 * h + 1, h, "pass1", 8., 8.)
            return Reference(e, 1. - abs(np.arange(-h, h + 1)) / h, "sym8", 3, .98)
        rows = _align([ref(10), ref(16), ref(20)], optimized_config())
        mid = rows.shape[1] // 2
        self.assertTrue(np.isnan(rows[0, mid + 11]))
        self.assertEqual(rows[0, mid + 10], 0.)
        a, q = _consensus(rows, 0)
        self.assertGreater(q[mid + 11], 0.)
        self.assertEqual(q[mid + 17], 0.)
        rows[0] = 500.
        b, r = _consensus(rows, 0)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(q, r)
        self.assertEqual(_consensus(rows[:2], 0), (None, None))

    def test_predictor_excludes_mask(self):
        x = record()[0]
        valid = np.ones(len(x), bool)
        valid[340:500] = False
        a, q = _predictor(x, valid, 6., 200, with_reliability=True)(340, 500)
        x[~valid] = 1.e9
        b = _predictor(x, valid, 6., 200)(340, 500)
        np.testing.assert_allclose(a, b, atol=1e-10)
        self.assertTrue(np.all((q >= 0.) & (q <= 1.)))
        self.assertIsNone(_predictor(x, ~np.ones(len(x), bool), 6., 200))

    def test_rollback(self):
        x, _ = record()
        first = adaptive_clean(x, options=AdaptiveOptions(refine=False))[0]
        with patch("cess_blr.adaptive.revise", return_value=(x * 3, {})):
            y, d = adaptive_clean(x)
        self.assertTrue(d["events"])
        self.assertTrue(all(e["rollback"] for e in d["events"]))
        np.testing.assert_array_equal(y, first)

    def test_buffered_and_overlap(self):
        x, _ = record(duration=67)
        y, steps = streaming_clean(x, fn=adaptive_clean)
        self.assertEqual(x.shape, y.shape)
        self.assertTrue(steps and np.all(np.isfinite(y)))
        z = overlap_add_clean(x, fn=adaptive_clean)
        self.assertEqual(z.shape, x.shape)
        self.assertTrue(np.isfinite(z).all())
        untouched = lambda seg, fs: (seg.copy(), {})
        for overlap in (0., .005, 4.):
            v = np.r_[x[:12000], 0., -0., .3]
            self.assertEqual(overlap_add_clean(v, overlap_s=overlap, fn=untouched).tobytes(),
                             v.tobytes())


if __name__ == "__main__":
    unittest.main()
