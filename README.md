# SHAP Waterfall with Post-hoc Calibrator

A [Claude Code](https://claude.com/claude-code) skill for **diagnosing and fixing per-instance SHAP waterfall charts when a post-hoc calibrator sits between the model and the displayed score** — the case where the chart's Final bar disagrees with the score chip beside it, and the obvious "rescale to fit" fix introduces a sign-flip bug for a different slice of instances.

[![license](https://img.shields.io/github/license/wan-huiyan/shap-waterfall-calibrator-skill)](LICENSE)
[![last commit](https://img.shields.io/github/last-commit/wan-huiyan/shap-waterfall-calibrator-skill)](https://github.com/wan-huiyan/shap-waterfall-calibrator-skill/commits)
[![Claude Code](https://img.shields.io/badge/Claude_Code-plugin-orange)](https://claude.com/claude-code)

## The bug this catches

You ship a per-instance explainability drawer that puts a **SHAP waterfall chart** next to a **score chip**:

- Score chip reads **30%** (post-calibration probability — what the predictions table stores).
- Waterfall's Base reads **50%**, walks up through positive contributions, and the **Final bar reads 80%** (raw model probability under sigmoid).
- Non-ML stakeholder: "the chart and the chip don't agree — which one is the real score?"

This is **not a data bug**. The bars live in **raw probability space** (`sigmoid(base + Σshap)`). The chip lives in **calibrated probability space** (`calibrator(sigmoid(base + Σshap))`). The numbers are both correct — they're just in different coordinate systems.

The naive fix — rescale the path so the Final bar lands on the chip — looks fine on the first ten instances you check and **fails catastrophically** on the eleventh: when calibration moves the score across the base in the *opposite* direction from the raw walk, the rescale factor goes negative and every bar's sign flips. Positive SHAP renders as a downward red bar; negative SHAP as an upward green bar. The "fix" is now a worse bug than the bug it was supposed to fix.

The skill walks you through:

1. Why the rescale-to-fit approach has a fundamental sign-flip bug.
2. Why a "negative-scale guard" workaround trades one inconsistency for another.
3. The correct fix: **apply the calibrator point-by-point to the cumulative-probability path** so every bar lives in calibrated space — Final == chip by construction (isotonic monotonicity), signs preserved by composition of monotonic functions.
4. The caveats the SHAP literature flags (additivity-in-log-odds loss, order-of-walk dependency, the maintainer-canonical "don't do this" position from `slundberg/shap` issues #899, #1196, discussion #4057).
5. A low-dependency-cost pattern for shipping the calibrator to a consumer service that doesn't have sklearn — extract `IsotonicRegression.X_thresholds_` / `y_thresholds_` to JSON, reproduce `predict()` via `np.interp` exactly.

## When to reach for this skill

- You have a **production binary classifier** (XGBoost, LightGBM, neural net) with a **post-hoc calibrator** (isotonic regression, Platt scaling, beta calibration) sitting between the raw model and the displayed score.
- You're rendering per-instance SHAP **waterfall charts** in a dashboard, app, drawer, modal, or report, and stakeholders see them.
- Symptoms (any of):
  - Final bar disagrees with the score chip beside it by a wide margin.
  - Bars have signs that disagree with `shap_value` sign (positive SHAP rendering downward).
  - Your renderer code has a `rawScale < 0 ? 1.0 : rawScale` pattern or similar guard.
  - You tried "rescale to fit the chip" and it broke a different slice of instances.

If none of those apply — you're rendering raw SHAP with no calibration layer, or you're using `KernelExplainer` on the composed pipeline already — this skill probably isn't for you.

## Why use this skill

The "naive fix" loop costs days. The pattern is:

1. **PR 1:** "fixed by rescaling the path to land at the chip." Looks great on 95% of instances. Ships.
2. **Bug report 24h later:** "this instance has all-positive SHAP values but the bars render as downward red bars."
3. **PR 2:** "added a negative-scale guard." Now the bars are right, but Final ≠ chip on 5% of instances.
4. **Bug report 48h later:** "this chart says Final=80% but the chip says 30%."
5. **PR 3:** rip out the rescale, apply calibrator point-by-point. Tests RED→GREEN. Ships.

This skill collapses that loop to PR 3 from the start. It also documents the **non-obvious caveats** (additivity loss, order dependency, the SHAP maintainers' alternative position) so an ML auditor can challenge the approach and you have the precedents ready.

## Installation

```bash
# Add the marketplace
/plugin marketplace add wan-huiyan/shap-waterfall-calibrator-skill

# Install the plugin
/plugin install shap-waterfall-with-post-hoc-calibrator@wan-huiyan-shap-waterfall-calibrator-skill
```

Or clone directly:

```bash
git clone https://github.com/wan-huiyan/shap-waterfall-calibrator-skill.git
cp -R shap-waterfall-calibrator-skill/plugins/shap-waterfall-with-post-hoc-calibrator ~/.claude/skills/
```

## Quick start

Once installed, the skill triggers automatically on prompts like:

> "The SHAP waterfall in our drawer says Final=80% but the score chip next to it says 30%. We tried rescaling the path to land at the chip and now bars are flipping for some students. What's the right fix?"

The skill will:

1. Identify the coordinate-system mismatch (raw bars + calibrated chip).
2. Walk through why the rescale-to-fit approach has a sign-flip bug for instances where calibration crosses the base.
3. Provide the point-by-point calibrated-path code pattern + the monotonicity argument for why Final lands at the chip and signs are preserved.
4. Surface the literature caveats (additivity loss, order dependency, SHAP-maintainer alternative) so the choice is defensible to an ML auditor.
5. Show the JSON-thresholds extraction pattern if the consumer service can't carry sklearn.

## Core pattern

```python
def walk_calibrated_path(base_value, sorted_features, calibrator):
    """Returns the cumulative calibrated-probability path (length N+1)."""
    raw_probs = [sigmoid(base_value)]
    running_logit = base_value
    for f in sorted_features:  # sorted by |shap_value| desc
        running_logit += f.shap_value
        raw_probs.append(sigmoid(running_logit))
    return calibrator.predict(raw_probs) * 100  # → percentages

# Then for each bar: delta_pp_i = calibrated_path[i+1] - calibrated_path[i]
```

By construction:

- `calibrated_path[-1] = calibrator(sigmoid(base + Σall_shap)) = calibrator(model_output) = chip score` → **Final bar lands at chip exactly**.
- Isotonic regression + sigmoid are both monotonic, so `delta_pp_i` has the same sign as `shap_value_i` → **bar signs preserved**.
- No rescale factor, no negative-scale guard, no special cases.

## Verification

The skill includes a four-check verification protocol:

1. **Final bar lands at chip** within ±0.01pp (float rounding only).
2. **Bar signs match shap_value** — if `shap_value > 0`, `delta_pp > 0`.
3. **No "negative-scale guard"** in the renderer code (if you see one, the wrong approach is still in play).
4. **End-to-end check** on an instance where raw and calibrated scores diverge — pull from production: any instance where the published score is in the bottom decile but raw model output isn't, or vice versa.

## Caveats the skill documents

- **Additivity in log-odds space is lost.** SHAP's `Σshap = model_output - E[model_output]` holds in raw log-odds, not in calibrated probability. Per-bar `delta_pp` depends on the bar's *position* in the walk. Inherited from `shap.links.logit`; the calibrator step extends but doesn't introduce the problem.
- **Order-of-walk dependency.** Largest `|shap|` first puts the biggest contributions where the curve is steepest. Pin the walk order in tests.
- **The SHAP maintainers' documented position is "don't do this."** Issues [#899](https://github.com/slundberg/shap/issues/899) and [#1196](https://github.com/slundberg/shap/issues/1196) requested `CalibratedClassifierCV` support and were closed as "not planned." [Discussion #4057](https://github.com/shap/shap/discussions/4057) recommends explaining the **uncalibrated** model and presenting the calibrated probability separately. The skill consciously chooses **visual coherence (Final == chip)** over the maintainer-canonical split — defensible for non-ML stakeholders; ML auditors generally prefer the canonical split.
- **The principled alternative is KernelSHAP on the composed pipeline.** Truly additive in calibrated space; O(2^n) sampling per instance, usually impractical for daily-batch SHAP on tens of thousands of instances.

## Shipping the calibrator without sklearn in the consumer

If your dashboard service can't carry sklearn (+30MB container, pickle-version constraints), extract the isotonic-regression thresholds to JSON and reproduce `predict()` via `np.interp`:

```python
# One-shot extraction (run with sklearn available):
import pickle, json
calibrator = pickle.load(open("calibrators.pkl", "rb"))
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

Verified to match `IsotonicRegression.predict()` within `1e-9` across 20 random samples per label.

## Limitations

- **Scope.** This skill is specifically for **isotonic-regression** (and other piecewise-monotonic) calibrators composed with **TreeSHAP-on-raw-output**. It does NOT address:
  - Temperature scaling or beta calibration (non-piecewise — the JSON-thresholds trick won't reproduce them).
  - SHAP values computed directly on the calibrated pipeline (`shap.KernelExplainer(calibrator ∘ model)` — different problem).
  - Multi-class classification (the skill assumes binary; extends in principle but isn't worked out here).
- **Coordinate-system choice is a values call.** The skill recommends rendering everything in calibrated space because non-ML stakeholders treat "Final == chip" as a correctness requirement. An ML auditor reviewing your model will reasonably prefer the SHAP-maintainer canonical: render raw SHAP, present calibrated score separately. Both are defensible. The skill calls this out explicitly.
- **Verification depth.** Final-bar-matches-chip and bar-signs-match-shap-value are necessary but not sufficient checks. They don't catch e.g. ordering bugs that swap *which* features appear in the top-5. Pair with golden-fixture tests on a pinned input.

## Provenance

This skill was extracted from a real production pipeline (XGBoost binary classifier + sklearn `IsotonicRegression` calibrator, dashboard rendering per-instance waterfall charts to non-ML stakeholders) where the bug-fix-bug-fix loop above played out across three pull requests:

- [`wan-huiyan/the-project-repo#889`](https://github.com/wan-huiyan/the-project-repo/pull/889) — `fix(drawer): 3-term SHAP waterfalls render with flipped signs` — first attempt, rescale-to-fit + negative-scale guard.
- [`wan-huiyan/the-project-repo#892`](https://github.com/wan-huiyan/the-project-repo/pull/892) — `feat(drawer): proper SHAP waterfalls + unified units in top-5 list` — improved bars but Final still in raw space.
- [`wan-huiyan/the-project-repo#895`](https://github.com/wan-huiyan/the-project-repo/pull/895) — `feat(drawer): render SHAP waterfall fully in calibrated probability space` — the correct fix, point-by-point calibration of the cumulative path.

All examples in the skill use generic ML framing; no client-identifying data.

## Related repos

- [`wan-huiyan/dashboard-audit-toolkit`](https://github.com/wan-huiyan/dashboard-audit-toolkit) — synchronous toolkit for end-to-end audit of live data dashboards (parallel cluster agents + the most common fix-shapes + the squash-merge gotcha). Sister repo if you're auditing the dashboard that hosts a chart like this.
- [`wan-huiyan/overnight-workflows`](https://github.com/wan-huiyan/overnight-workflows) — autonomous overnight workflows for client-facing delivery and insight discovery, with multi-agent review panels.

## Version history

- **1.0.0** (2026-05-15) — Initial publication. Extracted from production-validated pipeline; references include Lundberg & Lee 2017 (SHAP), Niculescu-Mizil & Caruana 2005 (isotonic calibration), and the Springer DAMI 2026 "Beyond Additivity" paper formalizing the additivity-loss problem.

## License

MIT — see [LICENSE](LICENSE).
