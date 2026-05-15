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
  (Final == chip by isotonic monotonicity; signs preserved by monotonicity).
  Includes a low-dependency-cost pattern for shipping the calibrator to
  consumer services (extract `IsotonicRegression.X_thresholds_` and
  `y_thresholds_` to JSON, reproduce `predict()` via `np.interp` exactly).
author: wan-huiyan
version: 1.0.0
date: 2026-05-15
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

The principled fix is to walk every cumulative probability through the
production calibrator, so the entire chart lives in calibrated probability
space:

```python
def walk_calibrated_path(base_value, sorted_features, calibrator):
    """Returns the cumulative calibrated-probability path (length N+1)."""
    raw_probs = [sigmoid(base_value)]
    running_logit = base_value
    for f in sorted_features:  # sorted by |shap_value| desc
        running_logit += f.shap_value
        raw_probs.append(sigmoid(running_logit))
    return calibrator.predict(raw_probs) * 100  # → percentages
```

Then for each bar, `delta_pp_i = calibrated_path[i+1] - calibrated_path[i]`.

### Why this works

- **Final bar lands at the chip exactly** (modulo float rounding): by
  construction `calibrated_path[-1] = calibrator(sigmoid(base + Σall_shap))
  = calibrator(model_output) = chip score`. This is the same formula the
  scoring job writes to the predictions table.
- **Bar signs preserved**: isotonic regression is monotonic, so if
  `raw_probs[i+1] > raw_probs[i]` (a positive SHAP contribution under
  sigmoid), then `calibrator(raw_probs[i+1]) >= calibrator(raw_probs[i])`,
  i.e. the delta has the same sign as `shap_value` (sigmoid is monotonic
  too; both compositions preserve sign).
- **No rescale, no guard needed**: the two failure modes from Approaches
  1 and 2 are eliminated structurally.

### Caveats the literature flags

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
- **The SHAP maintainers' documented position is "don't do this."**
  GitHub issues #899 and #1196 in `slundberg/shap` requested
  `CalibratedClassifierCV` support and were closed as "not planned."
  Discussion #4057 explicitly states isotonic regression "violates one of
  the core assumptions of SHAP: the model output must have semantic
  meaning in terms of expected prediction" and recommends explaining the
  **uncalibrated** model, then presenting the calibrated probability
  separately. The approach in this skill consciously chooses
  **visual coherence (Final == chip)** over the maintainer-canonical
  "explain on raw, show calibrated separately" pattern. Both are
  defensible; pick based on audience (non-ML stakeholders generally
  prefer the coherent chart, ML auditors generally prefer the canonical
  split).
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
~30MB + imposes pickle-version compatibility constraints). Solution:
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

**Verify exact reproduction.** Across 20 random samples per label, the
`np.interp` output should equal `IsotonicRegression.predict()` to within
1e-9. If you see any drift, your isotonic regressor isn't a pure step
function (rare — check whether it was fit with `out_of_bounds='clip'`
and `increasing=True`).

The same `X_thresholds_` / `y_thresholds_` trick works for ANY
piecewise-linear or piecewise-constant sklearn artifact (IsotonicRegression,
Platt scaling reframed, etc.). Won't work for non-piecewise calibrators
(temperature scaling, beta calibration — those need their own params).

## Verification

1. **Final bar lands at chip:** the last element of the calibrated path
   should equal `score * 100` within ±0.01pp (float rounding only).
2. **Bar signs match shap_value:** if `shap_value > 0`, delta_pp > 0
   (assuming non-zero shap). This holds by isotonic + sigmoid monotonicity.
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
  Nonlinear Explainability"](https://arxiv.org/html/2512.03112)
  (Springer DAMI 2026; arXiv:2512.03112) — formalizes the additivity-loss
  problem when composing SHAP with monotonic post-hoc transforms.
  Proposes Sparse Isotonic Shapley Regression as a framework that
  learns a monotonic T(·) restoring additivity in a transformed space.
  Cite this when the order-of-walk + non-additivity caveat is questioned.
- SHAP library — practitioner threads, no canonical fix in the library
  itself:
  - [Issue #899](https://github.com/slundberg/shap/issues/899) —
    TreeExplainer + CalibratedClassifierCV, closed as "not planned"
  - [Issue #1196](https://github.com/slundberg/shap/issues/1196) —
    same request, also closed
  - [Discussion #4057](https://github.com/shap/shap/discussions/4057) —
    SHAP + isotonic regression: maintainers' position is to explain
    the uncalibrated model and present calibrated probability separately
  - [Issue #238](https://github.com/slundberg/shap/issues/238) —
    origin of `link="logit"` parameter (the closest existing precedent
    for non-linear cumulative composition in SHAP visualizations)
- [SHAP waterfall plot docs](https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/plots/waterfall.html)
  — `link="logit"` for log-odds → probability composition; silent on
  additional calibration layers

## Notes

- The `model_version` field on SHAP rows should drive which calibrator
  artifact is loaded — calibrators retrain alongside models, so caching
  by `model_version` keeps the runtime self-consistent even mid-rollout.
- Re-extract the JSON artifact on every model retrain. A "wildcard
  fallback to latest artifact" with warning log keeps the dashboard
  rendering during the gap, but the math will be slightly off until you
  re-run the extraction script.
- Verified on a production XGBoost + sklearn IsotonicRegression pipeline
  (May 2026). Final bar matched chip within 0.01pp across the served
  instance population.
