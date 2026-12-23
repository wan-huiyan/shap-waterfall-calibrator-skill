"""python3 -m unittest discover -s tests   (needs numpy; scikit-learn for one test)"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                       / "plugins/shap-waterfall-with-post-hoc-calibrator/scripts"))
from calibrated_waterfall import calibrated_waterfall  # noqa: E402

# A calibrator with a flat step from 0.3 to 0.7, as isotonic regression produces
XS = [0.0, 0.3, 0.7, 1.0]
YS = [0.0, 0.2, 0.2, 0.9]


def calibrate(p):
    return np.interp(p, XS, YS)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class CalibratedWaterfallTest(unittest.TestCase):
    def test_last_bar_ends_at_the_score_and_no_bar_has_the_wrong_sign(self):
        rng = np.random.default_rng(0)
        for _ in range(500):
            base, shap = rng.normal(), rng.normal(size=8)
            score = float(calibrate(sigmoid(base + shap.sum())))
            w = calibrated_waterfall(base, shap, calibrate, score=score)
            self.assertAlmostEqual(w.base + w.deltas.sum(), score)
            self.assertTrue((w.deltas * np.sign(shap[w.order]) >= -1e-12).all())

    def test_flat_step_gives_a_zero_height_bar(self):
        w = calibrated_waterfall(0.0, [0.2], calibrate)  # raw 0.50 -> 0.55
        self.assertEqual(w.deltas[0], 0.0)

    def test_largest_shap_value_comes_first(self):
        w = calibrated_waterfall(0.0, [0.1, -2.0, 0.5], calibrate)
        self.assertEqual(list(w.order), [1, 2, 0])

    def test_decreasing_calibrator_is_refused(self):
        with self.assertRaisesRegex(ValueError, "decreasing"):
            calibrated_waterfall(0.0, [1.0], lambda p: 1 - p)

    def test_nan_from_the_calibrator_is_refused(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            calibrated_waterfall(0.0, [1.0], lambda p: np.full(p.shape, np.nan))

    def test_calibrator_that_returns_percentages_is_refused(self):
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            calibrated_waterfall(0.0, [1.0], lambda p: 100 * p)

    def test_score_from_another_model_is_refused(self):
        with self.assertRaisesRegex(ValueError, "wrong"):
            calibrated_waterfall(0.0, [1.0], calibrate, score=0.99)

    def test_empty_or_bad_input_is_refused(self):
        for shap in ([], [[1.0, 2.0]], [np.nan]):
            with self.subTest(shap=shap), self.assertRaises(ValueError):
                calibrated_waterfall(0.0, shap, calibrate)

    def test_one_base_value_per_class_is_refused(self):
        with self.assertRaisesRegex(ValueError, "one number"):
            calibrated_waterfall([-1.0, 1.0], [0.5], calibrate)
        self.assertEqual(calibrated_waterfall([0.0], [0.2], calibrate).base, 0.2)

    def test_thresholds_with_np_interp_match_isotonic_regression(self):
        try:
            from sklearn.isotonic import IsotonicRegression
        except ImportError:
            self.skipTest("scikit-learn not installed")
        rng = np.random.default_rng(1)
        x = rng.uniform(0.1, 0.9, 400)
        iso = IsotonicRegression(out_of_bounds="clip").fit(x, rng.random(400) < x)
        probe = np.linspace(0, 1, 1001)
        np.testing.assert_allclose(
            np.interp(probe, iso.X_thresholds_, iso.y_thresholds_), iso.predict(probe), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
