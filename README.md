# SHAP Waterfall with Post-hoc Calibrator

Your dashboard shows a calibrated score, and the SHAP waterfall beside it ends at a different
number. This is for ML engineers with that problem: one tested function that makes the chart end at
the score without any bar pointing the wrong way, and a [Claude Code](https://claude.com/claude-code)
skill that applies it.

![Three waterfalls for one row: raw bars miss the score, rescaled bars all flip, the calibrated walk ends at the score](proof/before_after.png)

One row from the public diabetes set bundled with scikit-learn. The score is 0.42. Raw bars end at
0.48. Stretching them to end at 0.42 makes the factor negative (-1.46), so `bmi`, which raises the
risk, is drawn lowering it. Walking the raw path through the calibrator ends at 0.42 with no wrong
sign.

| On all 111 explained rows | Result |
|---|---|
| rows where rescaling flips every bar | 9 |
| calibrated walk: bars against their SHAP value | 0 of 999 |
| calibrated walk: largest gap between last bar and score | 2.4e-15 |
| calibrated walk: **zero-height bars despite a non-zero SHAP value** | **687 of 999** |

Script: [`proof/before_after.py`](proof/before_after.py). Output: [`proof/output.txt`](proof/output.txt).

**Read the last row before you adopt this.** Isotonic calibrators have flat steps. A feature that
moves the raw probability within one step does not move the score, so its bar is empty. The promise
is "never the wrong sign", not "every bar shows something". Here the calibrator was fitted on only
110 rows; a smooth Platt calibrator on the same rows gave no empty bars.

[![license](https://img.shields.io/github/license/wan-huiyan/shap-waterfall-calibrator-skill)](LICENSE)
[![last commit](https://img.shields.io/github/last-commit/wan-huiyan/shap-waterfall-calibrator-skill)](https://github.com/wan-huiyan/shap-waterfall-calibrator-skill/commits)
[![Claude Code](https://img.shields.io/badge/Claude_Code-plugin-orange)](https://claude.com/claude-code)

## Install

In Claude Code, one command at a time:

```
/plugin marketplace add wan-huiyan/shap-waterfall-calibrator-skill
```

```
/plugin install shap-waterfall-with-post-hoc-calibrator@wan-huiyan-shap-waterfall-calibrator-skill
```

Or copy the skill folder:

```bash
git clone --depth 1 https://github.com/wan-huiyan/shap-waterfall-calibrator-skill.git /tmp/shap-waterfall-calibrator-skill
mkdir -p ~/.claude/skills && cp -R /tmp/shap-waterfall-calibrator-skill/plugins/shap-waterfall-with-post-hoc-calibrator ~/.claude/skills/shap-waterfall-with-post-hoc-calibrator
```

## The function

[`calibrated_waterfall.py`](plugins/shap-waterfall-with-post-hoc-calibrator/scripts/calibrated_waterfall.py)
needs only numpy. Copy it next to your renderer.

```python
from calibrated_waterfall import calibrated_waterfall

w = calibrated_waterfall(base_value, shap_values,   # one row, in log-odds
                         calibrator.predict,        # raw probability -> calibrated
                         score=chip_score)          # raises if the chart would not end here
for i, delta in zip(w.order, w.deltas):
    draw_bar(feature_names[i], delta)               # probabilities, 0 to 1
```

It raises an error for a calibrator that decreases or returns NaN, and for a score it cannot reach
(wrong model version, or SHAP values that are not in log-odds).

Without scikit-learn in the dashboard service, save `X_thresholds_` and `y_thresholds_` to JSON and
pass `lambda p: np.interp(p, xs, ys)`. This matches `IsotonicRegression(out_of_bounds="clip")`.

Tests: `python3 -m unittest discover -s tests` (numpy; one test also uses scikit-learn).

## When to use the skill

- The last bar disagrees with the score shown next to the chart.
- A positive SHAP value is drawn as a downward bar, or the reverse.
- Your renderer has something like `rawScale < 0 ? 1.0 : rawScale`.
- You tried "rescale to fit" and it broke some rows.

Ask, for example: "The SHAP waterfall says 80% but the score next to it says 30%. We rescaled the
path and now some bars are flipped." The skill explains why rescaling and a negative-scale guard
both fail, applies the function, and shows how to ship the calibrator without scikit-learn.

## Limits

- **Empty bars** on flat isotonic steps, as above.
- **Additivity in log-odds is lost.** A bar's height depends on where it falls in the walk.
- **Order matters.** Largest |SHAP| goes first; another order gives other heights with the same total.
- **Binary classification only**, with SHAP values on the model's log-odds output.
- **If a chart that ends at the score is not required**, you can explain the raw model and show the
  calibrated probability separately. KernelSHAP on the whole calibrated pipeline is another option,
  and much slower than TreeSHAP.

## Related repos

- [`dashboard-audit-toolkit`](https://github.com/wan-huiyan/dashboard-audit-toolkit): audit of live data dashboards.

## Version history

- **1.1.0** (2026-12-23): tested `calibrated_waterfall` function and public-data chart. The check is
  now "never the wrong sign", and flat steps are documented. Corrected a statement about the SHAP
  project's position and removed broken links.
- **1.0.0** (2026-05-15): first release.

## License

MIT. See [LICENSE](LICENSE).
