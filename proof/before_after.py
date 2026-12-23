#!/usr/bin/env python3
"""Show bars flipping sign under "rescale to fit", and the fix, on public data.

Data: the diabetes set bundled with scikit-learn (442 patients; Efron et al.,
"Least Angle Regression", 2004). Task: is progression one year later in the top
quarter? A class-weighted gradient-boosted model is fitted on half the rows, an
isotonic calibrator on a quarter, and the last quarter is explained with
TreeSHAP. Nothing is made up or edited.

Run:  python3 proof/before_after.py
Needs numpy, scikit-learn, shap, matplotlib. Writes proof/before_after.png and
proof/output.txt.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
import sklearn
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "plugins/shap-waterfall-with-post-hoc-calibrator/scripts"))
from calibrated_waterfall import calibrated_waterfall  # noqa: E402

UP, DOWN, INK, MUTED, GRID = "#e34948", "#2a78d6", "#0b0b0b", "#52514e", "#e7e7e7"


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def arrow(ax, k, start, end, colour, wrong, head):
    """A bar with a pointed end, so the direction it is drawn in can be seen."""
    tip = min(head, abs(end - start)) * np.sign(end - start)
    top, bottom = k - 0.32, k + 0.32
    ax.fill([start, end - tip, end, end - tip, start], [top, top, k, bottom, bottom],
            color=colour, linewidth=0)
    if wrong:
        ax.fill([start, end - tip, end, end - tip, start], [top, top, k, bottom, bottom],
                facecolor="none", edgecolor="white", hatch="////", linewidth=0)


def main():
    data = load_diabetes()
    X, y = data.data, (data.target > np.quantile(data.target, 0.75)).astype(int)
    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
    X_cal, X_test, y_cal, _ = train_test_split(X_rest, y_rest, test_size=0.5, random_state=0, stratify=y_rest)
    weight = np.where(y_train == 1, (y_train == 0).sum() / (y_train == 1).sum(), 1.0)
    model = GradientBoostingClassifier(n_estimators=60, max_depth=2, random_state=0)
    model.fit(X_train, y_train, sample_weight=weight)
    calibrator = IsotonicRegression(out_of_bounds="clip").fit(model.predict_proba(X_cal)[:, 1], y_cal)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    base_value = float(np.ravel(explainer.expected_value)[0])
    raw_base = sigmoid(base_value)
    scores = calibrator.predict(model.predict_proba(X_test)[:, 1])

    flipped_rows, wrong_fixed, zero_fixed, total_bars, worst_gap = [], 0, 0, 0, 0.0
    wrong_rescaled = 0
    for i, row in enumerate(shap_values):
        w = calibrated_waterfall(base_value, row, calibrator.predict, score=scores[i])
        signs = np.sign(row[w.order])
        raw_path = sigmoid(base_value + np.concatenate([[0], np.cumsum(row[w.order])]))
        raw_bars = np.diff(raw_path)
        scale = (scores[i] - raw_base) / (raw_path[-1] - raw_base)
        if scale < 0:
            flipped_rows.append((np.abs(raw_bars * scale).max(), i, scale))
        wrong_rescaled += int((raw_bars * scale * signs < -1e-12).sum())
        wrong_fixed += int((w.deltas * signs < -1e-12).sum())
        zero_fixed += int(((w.deltas == 0) & (signs != 0)).sum())
        total_bars += int((signs != 0).sum())
        worst_gap = max(worst_gap, abs(w.final - scores[i]))

    platt = LogisticRegression(C=1e6).fit(model.predict_proba(X_cal)[:, 1:], y_cal)
    platt_predict = lambda p: platt.predict_proba(np.asarray(p).reshape(-1, 1))[:, 1]
    platt_scores = platt_predict(model.predict_proba(X_test)[:, 1])
    platt_wrong = platt_zero = 0
    for i, row in enumerate(shap_values):
        w = calibrated_waterfall(base_value, row, platt_predict, score=platt_scores[i])
        signs = np.sign(row[w.order])
        platt_wrong += int((w.deltas * signs < -1e-12).sum())
        platt_zero += int(((w.deltas == 0) & (signs != 0)).sum())

    if not flipped_rows:
        raise SystemExit("no row flips on this setup; nothing to show")
    _, pick, scale = max(flipped_rows)
    row = shap_values[pick]
    w = calibrated_waterfall(base_value, row, calibrator.predict, score=scores[pick])
    names = [data.feature_names[j] for j in w.order]
    raw_path = sigmoid(base_value + np.concatenate([[0], np.cumsum(row[w.order])]))
    rescaled = raw_base + (raw_path - raw_base) * scale
    fixed = w.base + np.concatenate([[0], np.cumsum(w.deltas)])
    score = scores[pick]

    lines = [
        f"scikit-learn {sklearn.__version__}, shap {shap.__version__}, numpy {np.__version__}",
        f"rows explained: {len(shap_values)}, bars with a non-zero SHAP value: {total_bars}",
        f"rows where the rescale factor is negative (every bar flips): {len(flipped_rows)}",
        f"rescale to fit: bars pointing against their SHAP value: {wrong_rescaled}",
        f"calibrated walk: bars pointing against their SHAP value: {wrong_fixed}",
        f"calibrated walk: zero-height bars with a non-zero SHAP value (flat steps): {zero_fixed}",
        f"calibrated walk: largest gap between last bar and score: {worst_gap:.1e}",
        f"isotonic fitted on {len(y_cal)} rows, {len(calibrator.X_thresholds_)} thresholds",
        f"same walk with a Platt (sigmoid) calibrator: wrong-sign bars {platt_wrong}, zero-height bars {platt_zero}",
        "",
        f"row shown (the negative-factor row with the largest rescaled bar): test row {pick}",
        f"raw probability {raw_path[-1]:.3f}, score shown to the user {score:.3f}, rescale factor {scale:.2f}",
        f"{'feature':8} {'SHAP':>7} {'raw bar':>8} {'rescaled':>9} {'calibrated':>11}",
    ]
    for k, name in enumerate(names):
        lines.append(f"{name:8} {row[w.order[k]]:+7.3f} {np.diff(raw_path)[k]:+8.3f} "
                     f"{np.diff(rescaled)[k]:+9.3f} {w.deltas[k]:+11.3f}")
    (HERE / "output.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4), sharey=True, facecolor="white")
    panels = [
        ("1. Raw bars (top to bottom)", raw_path, f"ends at {raw_path[-1]:.2f}, score is {score:.2f}"),
        ("2. Rescaled to fit: every bar flips", rescaled, f"ends at {score:.2f}, arrows point the wrong way"),
        ("3. Calibrated walk (the fix)", fixed, f"ends at {score:.2f}, no wrong sign"),
    ]
    lows = min(path.min() for _, path, _ in panels)
    highs = max(path.max() for _, path, _ in panels)
    for ax, (title, path, note) in zip(axes, panels):
        for k in range(len(names)):
            value, start, end = row[w.order[k]], path[k], path[k + 1]
            colour = UP if value > 0 else DOWN if value < 0 else MUTED
            step = end - start
            if abs(step) < 1e-12:
                ax.plot([start, start], [k - 0.32, k + 0.32], color=colour, lw=2)
                ax.text(start + 0.012, k, "0", va="center", fontsize=8, color=MUTED)
                continue
            arrow(ax, k, start, end, colour, step * value < -1e-12, head=0.018)
            if abs(step) >= 0.05:
                ax.text(max(start, end) + 0.012, k, f"{step:+.2f}", va="center", fontsize=8.5, color=INK)
        ax.axvline(score, color=INK, lw=1.2, ls="--")
        ax.set_title(f"{title}\n{note}", fontsize=10.5, color=INK, loc="left")
        ax.set_xlim(lows - 0.03, highs + 0.09)
        ax.set_xlabel("probability", color=MUTED, fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_yticks(range(len(names)), [f"{n}  {row[w.order[k]]:+.2f}" for k, n in enumerate(names)])
    axes[0].invert_yaxis()
    handles = [matplotlib.patches.Patch(color=UP, label="SHAP value raises the risk"),
               matplotlib.patches.Patch(color=DOWN, label="SHAP value lowers the risk"),
               matplotlib.patches.Patch(facecolor=MUTED, hatch="////", edgecolor="white",
                                        label="bar drawn the wrong way"),
               matplotlib.lines.Line2D([], [], color=INK, ls="--", label="score shown to the user")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(HERE / "before_after.png", dpi=150)


if __name__ == "__main__":
    main()
