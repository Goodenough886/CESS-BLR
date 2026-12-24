"""Standalone unit tests for out-of-sample equal-attenuation cross-calibration utilities."""
import unittest
import numpy as np

from cess_blr import (
    calibrate_equal_attenuation_gain,
    calibrate_natural_peak_gain,
    cross_calibrate_equal_attenuation,
    natural_peak_attenuation_curve,
    net_projection_attenuation,
    scale_cleaner_output,
    strict_local_at_clean,
    strict_local_clean,
)


class StandaloneEqualAttenuationTests(unittest.TestCase):
    def _make_paired_cohort(self, n_units: int = 10, fs: float = 200.0, duration_s: float = 12.0, seed: int = 42):
        rng = np.random.default_rng(seed)
        n = int(round(fs * duration_s))
        t = np.arange(n) / fs
        S = np.empty((n_units, n), dtype=float)
        X = np.empty((n_units, n), dtype=float)
        for i in range(n_units):
            bg = (
                12.0 * np.sin(2 * np.pi * (1.5 + 0.1 * (i % 4)) * t + 0.3 * i)
                + 8.0 * np.sin(2 * np.pi * 10.0 * t + 0.5 * i)
                + 2.5 * rng.standard_normal(n)
            )
            art = np.zeros(n)
            for c in (2.5, 6.0, 9.5):
                u = (t - (c + 0.08 * (i % 3))) / np.where(t < c, 0.10, 0.18)
                m = np.abs(u) <= 1.0
                art[m] += (180.0 + 10.0 * (i % 4)) * 0.5 * (1.0 + np.cos(np.pi * u[m]))
            S[i] = bg
            X[i] = bg + art
        return S, X

    def test_linear_projection_scaling_and_clean_perturbation_subtraction(self):
        S, X = self._make_paired_cohort(n_units=4)
        s, x = S[0], X[0]
        y_at, _ = strict_local_at_clean(x, 200.0)
        z_clean, _ = strict_local_at_clean(s, 200.0)

        q1 = net_projection_attenuation(s, x, y_at, z_clean)
        self.assertGreater(q1, 0.85)

        g = 0.80 / q1
        y_scaled = scale_cleaner_output(x, y_at, g)
        z_scaled = scale_cleaner_output(s, z_clean, g)
        qg = net_projection_attenuation(s, x, y_scaled, z_scaled)
        self.assertAlmostEqual(qg, 0.80, places=10)

        # Artificial whole-trace low-frequency bias on both mixed and clean traces
        # must cancel out when `cleaned_clean` is supplied.
        bias = 15.0 * np.sin(2 * np.pi * 2.0 * np.arange(len(s)) / 200.0)
        q_with_clean = net_projection_attenuation(s, x, y_at - bias, z_clean - bias)
        self.assertAlmostEqual(q_with_clean, q1, places=10)

    def test_gain_calibration_and_unmatched_ceiling_detection(self):
        matched = calibrate_equal_attenuation_gain([0.92, 0.96, 0.94], target=0.80)
        self.assertEqual(matched["status"], "matched")
        self.assertFalse(matched["saturated"])
        self.assertAlmostEqual(float(matched["calibration_scaled_attenuation"]), 0.80, places=12)

        ceiling = calibrate_equal_attenuation_gain([0.65, 0.68, 0.66], target=0.80, tolerance=0.02)
        self.assertEqual(ceiling["status"], "unmatched_ceiling")
        self.assertTrue(ceiling["saturated"])
        self.assertEqual(float(ceiling["gain"]), 1.0)

    def test_five_fold_cross_calibration_at_beats_core_off_blink(self):
        S, X = self._make_paired_cohort(n_units=10)
        Y_at = np.array([strict_local_at_clean(x, 200.0)[0] for x in X])
        Z_at = np.array([strict_local_at_clean(s, 200.0)[0] for s in S])
        Y_core = np.array([strict_local_clean(x, 200.0)[0] for x in X])
        Z_core = np.array([strict_local_clean(s, 200.0)[0] for s in S])

        res_at = cross_calibrate_equal_attenuation(S, X, Y_at, Z_at, target=0.80, n_folds=5)
        res_core = cross_calibrate_equal_attenuation(S, X, Y_core, Z_core, target=0.80, n_folds=5)

        self.assertEqual(res_at["status"], "matched")
        self.assertEqual(res_core["status"], "matched")
        self.assertAlmostEqual(res_at["achieved_attenuation_mean"], 0.80, delta=0.015)
        self.assertAlmostEqual(res_core["achieved_attenuation_mean"], 0.80, delta=0.015)
        self.assertLessEqual(res_at["off_rrmse_mean"], res_core["off_rrmse_mean"])

    def test_natural_peak_attenuation_curve_and_crossing(self):
        S, X = self._make_paired_cohort(n_units=3, duration_s=15.0, seed=7)
        peaks = np.array([500, 1200, 1900], dtype=int)
        curves = []
        grid = None
        for i in range(3):
            y_at, _ = strict_local_at_clean(X[i], 200.0)
            grid, c = natural_peak_attenuation_curve(X[i], y_at, peaks, fs=200.0)
            curves.append(c)
        g50 = calibrate_natural_peak_gain(grid, np.vstack(curves), target=0.50)
        self.assertIsNotNone(g50)
        self.assertGreater(g50, 0.25)
        self.assertLess(g50, 0.90)


if __name__ == "__main__":
    unittest.main()
