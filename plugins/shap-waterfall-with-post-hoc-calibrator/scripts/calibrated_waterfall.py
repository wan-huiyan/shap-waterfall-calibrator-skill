"""SHAP waterfall in calibrated probability space. Needs numpy only.

    from calibrated_waterfall import calibrated_waterfall
    w = calibrated_waterfall(base_value, shap_values,
                             lambda p: np.interp(p, x_thresholds, y_thresholds),
                             score=chip_score)
    for i, delta in zip(w.order, w.deltas):
        draw_bar(feature_names[i], delta)      # probability, 0..1

base_value and shap_values must be in log-odds (TreeSHAP on a binary tree
model's raw output). calibrate takes an array of raw probabilities and returns
calibrated ones, and must never decrease.

What holds: the last bar ends at calibrate(raw probability), and no bar points
against its SHAP value. A bar can have zero height: isotonic calibrators have
flat steps, and a feature that moves the raw probability within one step does
not move the score.
"""
from typing import NamedTuple

import numpy as np


class Waterfall(NamedTuple):
    base: float         # calibrated probability before any feature
    order: np.ndarray   # feature indexes, largest |SHAP| first
    deltas: np.ndarray  # one bar height per entry of order
    final: float        # calibrated probability after all features


def calibrated_waterfall(base_value, shap_values, calibrate, score=None, tolerance=1e-6):
    shap_values = np.asarray(shap_values, dtype=float)
    if np.size(base_value) != 1:
        raise ValueError("base_value must be one number: pick the entry for the class the "
                         "SHAP values explain")
    base_value = float(np.ravel(base_value)[0])
    if shap_values.ndim != 1 or shap_values.size == 0:
        raise ValueError("shap_values must be one row of values for one instance")
    if not (np.isfinite(base_value) and np.isfinite(shap_values).all()):
        raise ValueError("base_value and shap_values must be finite")

    order = np.argsort(-np.abs(shap_values), kind="stable")
    logits = base_value + np.concatenate([[0.0], np.cumsum(shap_values[order])])
    raw = 1.0 / (1.0 + np.exp(-np.clip(logits, -500, 500)))
    path = np.asarray(calibrate(raw), dtype=float)
    if path.shape != raw.shape or not np.isfinite(path).all():
        raise ValueError("calibrate must return one finite probability per input "
                         "(IsotonicRegression needs out_of_bounds='clip')")
    if ((path < 0) | (path > 1)).any():
        raise ValueError("calibrate must return probabilities between 0 and 1")

    deltas = np.diff(path)
    if (deltas * np.sign(shap_values[order]) < -1e-12).any():
        raise ValueError("a bar points against its SHAP value: calibrate is decreasing")
    if score is not None and not abs(path[-1] - score) <= tolerance:
        raise ValueError(
            f"the last bar ends at {path[-1]:.6f} but the score is {score:.6f}: wrong "
            "calibrator or model version, or SHAP values that are not in log-odds")
    return Waterfall(float(path[0]), order, deltas, float(path[-1]))
