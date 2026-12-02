"""
Builds outputs/phase2a/fig_gradewise_r2.png: R2 on UNSEEN grades only (grade-wise 6-fold and leave-one-grade-out),
original-configuration models. Reads outputs/v2_validation/validation_summary.json; writes ONE new file; never
touches models, metric files or existing figures. Error bars are drawn only for a protocol/model that has more than
one stored run (SD of that model's own stored runs under that protocol); a single run gets NO error bar.   Run from the project root:  python src/make_gradewise_figure.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "outputs" / "v2_validation" / "validation_summary.json"
OUT = ROOT / "outputs" / "phase2a" / "fig_gradewise_r2.png"
TARGETS = ["Tensile_Strength_MPa", "Yield_Strength_MPa", "Hardness_HB", "Fatigue_Strength_MPa", "Thermal_Conductivity_W_mK"]
TITLES = {"Tensile_Strength_MPa": "Tensile", "Yield_Strength_MPa": "Yield", "Hardness_HB": "Hardness (caution)",
          "Fatigue_Strength_MPa": "Fatigue", "Thermal_Conductivity_W_mK": "Thermal cond. (experimental)"}
FAMILIES = ["RandomForest", "GradientBoosting", "ANN_MLP"]
FAMILY_LABELS = {"RandomForest": "Random Forest", "GradientBoosting": "Gradient Boosting", "ANN_MLP": "Neural network (MLP)"}
PROTOCOLS = [("grade_6fold", "grade-wise\n6-fold"), ("grade_LOGO", "leave-one-\ngrade-out")]
COLORS = ["#4C78A8", "#F58518", "#54A24B"]


def main(out=OUT, summary=SUMMARY):
    s = json.load(open(summary))["protocols"]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.9), sharey=False)
    w = 0.26
    for ax, t in zip(axes, TARGETS):
        for j, fam in enumerate(FAMILIES):
            vals = [s[p]["results"][fam]["summary"][t]["R2"]["mean"] for p, _ in PROTOCOLS]
            xs = np.arange(len(PROTOCOLS)) + (j - 1) * w
            ax.bar(xs, vals, w, color=COLORS[j], label=FAMILY_LABELS[fam] if t == TARGETS[0] else None)
            for x, (p, _), v in zip(xs, PROTOCOLS, vals):
                blk = s[p]["results"][fam]
                if len(blk["seeds"]) > 1:   # SD of this model's own stored runs under this protocol
                    ax.errorbar([x], [v], yerr=[blk["summary"][t]["R2"]["std"]], fmt="none", ecolor="k", capsize=2, lw=1)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(PROTOCOLS)))
        ax.set_xticklabels([lab for _, lab in PROTOCOLS], fontsize=8)
        ax.set_title(TITLES[t], fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("R2 on unseen grades")
    axes[0].legend(fontsize=7, loc="upper left", ncol=1)
    fig.suptitle("Accuracy on unseen grades (generated data, no external validation; R2 <= 0 = no better than the mean; "
                 "error bars only where a model has more than one stored run)", fontsize=10)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return Path(out)


if __name__ == "__main__":
    print("wrote", main())
