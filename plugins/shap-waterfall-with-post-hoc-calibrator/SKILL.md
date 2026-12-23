---
name: shap-waterfall-with-post-hoc-calibrator
description: |
  Diagnose and fix per-instance SHAP waterfall charts in production dashboards
  where a post-hoc calibrator (isotonic regression, Platt scaling) sits between
  the raw model and the displayed score. Use when: (1) the waterfall's Final
  bar disagrees with the score chip beside it (e.g. Final says 80%, chip says
  30%), (2) bars appear to have flipped signs vs SHAP (positive SHAP rendering
  as a downward bar), (3) "naive fix" of rescaling the path to land at the
  chip score produces sign-flip artifacts for some instances, (4) you're
  composing TreeSHAP / KernelSHAP on raw XGBoost output with an isotonic
  calibrator on top and the explanation visualization mixes coordinate
  systems. Covers why the rescale-to-fit approach has a fundamental sign-
  flip bug, why a "negative-scale guard" workaround trades one inconsistency
  for another, and the correct fix: apply the calibrator point-by-point to
  the cumulative-probability path so every bar lives in calibrated space
  (Final == chip; no bar points against its SHAP value, though flat steps
  in the calibrator can give a zero-height bar).
  Includes a low-dependency-cost pattern for shipping the calibrator to
  consumer services (extract `IsotonicRegression.X_thresholds_` and
  `y_thresholds_` to JSON, reproduce `predict()` via `np.interp` exactly).
author: wan-huiyan
version: 1.1.0
date: 2026-12-23
---

# SHAP waterfall with a post-hoc calibrator

## Problem

A binary classifier (e.g. XGBoost) outputs raw log-odds; SHAP values are
computed on that raw output; a post-hoc isotonic-regression calibrator
maps the raw probability to a calibrated probability for production. The
**score chip** in your UI shows the calibrated value. The **SHAP waterfall
chart** beside it shows contributions in raw probability space:

```
Base = sigmoid(model.base_value)
bar_i = sigmoid(base_value + Σshap[0..i+1]) − sigmoid(base_value + Σshap[0..i])
Final = sigmoid(base_value + Σall_shap)
```

For instances where the calibrator is aggressive (a real production pattern
for binary-classification models trained with `scale_pos_weight` or any
class imbalance), the chart's Final bar can disagree with the chip
dramatically — e.g. raw 80%, calibrated 30%, base 50%. Non-ML stakeholders
read this as a bug.

## Wrong approaches you'll be tempted to try

### Approach 1: rescale the path to land at the chip

Compute `scale = (chip_score - base) / (raw_final - base)`, then `aligned_i
= base + (raw_i - base) * scale`. Sounds natural. **Fails catastrophically**
when calibration moves the score across the base in the *opposite*
direction from the raw walk:

- Raw walks from 50% (base) up to 80% (raw model)
- Calibrator pulls 80% → 30% calibrated
- `scale = (30 − 50) / (80 − 50) = −0.67` → **NEGATIVE**
- Every bar's sign flips after rescale — positive SHAP renders as downward
  red bar, negative SHAP as upward green bar. The "fix" reintroduces the
  exact bug it was supposed to solve.

### Approach 2: negative-scale guard

Detect `scale < 0` and fall back to `scale = 1` (uncalibrated walk),
preserving bar signs at the cost of the Final bar landing at raw rather
than at the chip. Trades a sign-flip bug for a Final-vs-chip mismatch bug.
Non-ML stakeholders see "Final 80% / chip 30%" with no explanation and
still file the same support ticket.

### Approach 3: skip the chart anchor

Drop the rescale; render raw bars + raw Final. Now the chart is
mathematically consistent (bars sum to Final) but Final ≠ chip. Same
ticket.

**None of these work because they're all trying to paper over a category
error: the bars are in raw probability space, the chip is in calibrated
space.**

## Correct approach: apply the calibrator point-by-point

The fix is to walk every cumulative probability through the production
calibrator, so the whole chart is in calibrated probability. Use the tested
function that ships with this skill
(`scripts/calibrated_waterfall.py`, numpy only) rather than writing it again:

```python
import sys; sys.path.insert(0, "${CLAUDE_SKILL_DIR}/scripts")
from calibrated_waterfall import calibrated_waterfall

w = calibrated_waterfall(base_value, shap_values,      # both in log-odds
                         calibrator.predict,           # raw probability -> calibrated
                         score=chip_score)
# w.base, then one bar w.deltas[k] for feature w.order[k], ending at w.final
```

In a consumer service, copy the file next to the renderer. Probabilities are
0 to 1, so scale by 100 where you draw.

At its core:

```python
order = np.argsort(-np.abs(shap_values), kind="stable")
logits = base_value + np.concatenate([[0.0], np.cumsum(shap_values[order])])
path = calibrate(1 / (1 + np.exp(-logits)))
deltas = np.diff(path)        # one bar per feature
```

### Why this works

- **Final bar lands at the chip** (to float rounding): `path[-1] =
  calibrator(sigmoid(base + Σall_shap)) = calibrator(model_output) = chip score`.
  Passing `score=` makes the function raise if it does not, which catches a
  calibrator from another model version.
- **Never the wrong sign**: sigmoid is increasing and isotonic regression never
  decreases, so a positive SHAP value cannot give a downward bar, nor a negative
  one an upward bar.
- **No rescale, no guard**: the failures in Approaches 1 and 2 cannot happen.

### Flat steps give zero-height bars

Isotonic regression is a staircase with flat parts. A feature that moves the raw
probability inside one flat part does not move the score, so its bar has zero
height even though its SHAP value is not zero. So the test is "never the wrong
sign", not "same sign". This can be most of the chart: in this repo's example
(calibrator fitted on 110 rows) 687 of 999 non-zero SHAP values gave a zero bar.
A Platt (sigmoid) calibrator on the same rows gave none. Show zero bars as "no
change to the score", and fit isotonic on enough rows.

### Other caveats

- **Additivity in log-odds space is lost.** SHAP's additive property
  (`Σshap = model_output - E[model_output]`) holds in raw log-odds, not
  in calibrated probability. Each bar's `delta_pp` depends on its
  *position* in the walk (sigmoid + calibrator are non-linear), so two
  instances with the same SHAP value for the same feature can show
  different bar magnitudes. This is **inherited from `shap.links.logit`**
  (which already composes SHAP with sigmoid for log-odds → probability
  display); the isotonic calibrator step extends but does not introduce
  the problem.
- **Order-of-walk dependency.** Walking features in `|shap|` desc puts
  the largest contributions where the curve is steepest. Walking in a
  different order produces different per-bar deltas (totals agree). Pin
  the walk order in tests so changes are flagged.
- **Another option is to explain the raw model and show the calibrated
  probability separately.** The chart then stays additive in log-odds and its
  last bar does not equal the score. Pick by audience: readers who expect the
  chart to end at the score need the calibrated walk.
- **The principled alternative is KernelSHAP on the composed pipeline.**
  Wrap `f' = calibrator ∘ sigmoid ∘ model` as a black-box and call
  `shap.KernelExplainer(f', background_data).shap_values(x)`. Result:
  Shapley values that are truly additive in calibrated-probability space,
  no order-of-walk artifact. Cost: O(2^n) sampling per instance, losing
  TreeSHAP's exact computation — usually impractical for daily-batch
  SHAP on hundreds of features × tens of thousands of instances. If
  scoring volumes are smaller, consider this path.

## Shipping the calibrator without an sklearn dep in the consumer

A typical concern: the scoring job has sklearn, but the dashboard service
that renders the waterfall doesn't (and adding it inflates the container
and pickle-version constraints). Solution:
**extract the isotonic-regression thresholds to JSON, reproduce
`predict()` via `np.interp`:**

```python
# One-shot extraction (run in a venv with sklearn + GCS auth):
import pickle, json, numpy as np
calibrator = pickle.load(open("calibrators.pkl", "rb"))  # dict[label, IsotonicRegression]
out = {"labels": {}}
for label, calib in calibrator.items():
    out["labels"][label] = {
        "X_thresholds": calib.X_thresholds_.tolist(),
        "y_thresholds": calib.y_thresholds_.tolist(),
        "X_min": float(calib.X_min_),
        "X_max": float(calib.X_max_),
    }
json.dump(out, open("calibrators.json", "w"))

# Runtime (no sklearn needed):
import numpy as np
spec = out["labels"]["positive_class"]
calibrated = np.interp(
    np.clip(raw_probs, spec["X_min"], spec["X_max"]),
    spec["X_thresholds"],
    spec["y_thresholds"],
)
```

**Why this reproduces it.** `IsotonicRegression.predict` is linear
interpolation between its thresholds, so `np.interp` matches it when the
regressor was fitted with `out_of_bounds="clip"` (the default, `"nan"`, returns
NaN outside the fitted range where `np.interp` clips). Check on a grid after
every extraction:

```python
probe = np.linspace(0, 1, 1001)
assert np.allclose(np.interp(probe, spec["X_thresholds"], spec["y_thresholds"]),
                   calib.predict(probe), atol=1e-9)
```

This works for piecewise-linear calibrators such as isotonic regression. Platt
scaling, temperature scaling and beta calibration are smooth curves: export
their parameters and write the formula instead.

## Verification

1. **Final bar lands at chip:** the last element of the calibrated path
   should equal `score * 100` within ±0.01pp (float rounding only).
2. **No bar points against its SHAP value:** `delta * shap_value >= 0` for
   every bar. Zero is allowed (flat steps).
3. **No "negative-scale guard" in the renderer code.** If you see a
   `rawScale < 0 ? 1.0 : rawScale` pattern or similar, the rescale-to-fit
   approach is still in play and the underlying composition is wrong.
4. **End-to-end:** open an instance whose raw and calibrated scores
   diverge (pull from production data: any instance where the published
   score is in the bottom decile but raw model output isn't, or vice
   versa). Confirm Final bar matches chip exactly.

## Related skills

- See `shap` (K-Dense Inc.) for the broader SHAP toolkit reference
- See `route-mock-stub-drifts-behind-renderer-json-shape` for the related
  trap of mocks not exercising new payload fields
- See `ui-data-hiding-grep-every-render-surface` for the trap of fixing
  the bug on one surface but missing sibling surfaces (e.g. drawer
  waterfall vs a legacy explorer modal)

## References

- Lundberg & Lee 2017, ["A Unified Approach to Interpreting Model
  Predictions"](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)
  (NeurIPS) — original SHAP, defines additivity in model output space
- Niculescu-Mizil & Caruana 2005, "Predicting Good Probabilities with
  Supervised Learning" (ICML) — foundational on Platt + isotonic
  post-hoc calibration
- Guo et al. 2017, "On Calibration of Modern Neural Networks" (ICML) —
  temperature scaling, calibration vs accuracy tradeoffs
- ["Beyond Additivity: Sparse Isotonic Shapley Regression toward
  Nonlinear Explainability"](https://arxiv.org/abs/2512.03112)
  (arXiv:2512.03112) — on attributions when the payoff is not additive;
  proposes learning a monotonic transform that restores additivity.
- [SHAP waterfall plot docs](https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/plots/waterfall.html)
- Related user questions in the SHAP repo:
  [#899](https://github.com/shap/shap/issues/899),
  [#1196](https://github.com/shap/shap/issues/1196)

## Notes

- The `model_version` field on SHAP rows should drive which calibrator
  artifact is loaded — calibrators retrain alongside models, so caching
  by `model_version` keeps the runtime self-consistent even mid-rollout.
- Re-extract the JSON artifact on every model retrain. A "wildcard
  fallback to latest artifact" with warning log keeps the dashboard
  rendering during the gap, but the math will be slightly off until you
  re-run the extraction script.
- The repo's `proof/before_after.py` shows the sign flip and the fix on a public
  dataset.
