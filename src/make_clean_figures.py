"""
Builds outputs/phase2a/fig_interval_coverage.png: a clean replacement for the dashboard's interval-coverage figure.

Same stored numbers as the original figure (read via metrics_v2.conformal_table from the stored validation summary;
nothing is recomputed, nothing is retrained), but with user-facing model labels and generated-data wording in all
visible text. The original figure (outputs/v2_validation/figures/fig_v2_interval_coverage.png) is not touched; this
script writes ONE new file and only to the given path.   Run from the project root:
    python src/make_clean_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_v2 as m2  # noqa: E402
import prediction_reliability as rel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase2a" / "fig_interval_coverage.png"
TGT = ["Tensile_Strength_MPa", "Yield_Strength_MPa", "Hardness_HB", "Fatigue_Strength_MPa", "Thermal_Conductivity_W_mK"]
SHORT = {"Tensile_Strength_MPa": "Tensile", "Yield_Strength_MPa": "Yield", "Hardness_HB": "Hardness",
         "Fatigue_Strength_MPa": "Fatigue", "Thermal_Conductivity_W_mK": "Thermal cond."}
PROTOCOL_TITLES = {"grade_6fold": "Grade-wise 6-fold", "category_LOCO_nocat": "Leave-category-out (no category feature)"}
# (stored model key, stored interval name, legend text, colour, marker)
SERIES = [("RandomForest_tuned", "grade-grouped conformal 90%", "grade-grouped conformal interval", "#4c78a8", "o"),
          ("GradientBoosting_tuned", "grade-grouped conformal 90%", "grade-grouped conformal interval", "#f58518", "o"),
          ("RandomForest", "RF tree 5-95 band (original, uncalibrated)", "raw tree-percentile band (uncalibrated)", "#b0b0b0", "x")]


def main(out=OUT, summary=None):
    s = summary or m2.load_summary()
    ct = m2.conformal_table(s)
    protos = [p for p in PROTOCOL_TITLES if p in ct.protocol.unique()]
    fig, axes = plt.subplots(1, len(protos), figsize=(6.5 * len(protos), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, protos):
        sub = ct[ct.protocol == p]
        for fam, iv_, legend, col, mk in SERIES:
            d = sub[(sub.family == fam) & (sub.interval == iv_)].set_index("target").reindex(TGT)
            if d["coverage"].isna().all():
                continue
            ax.plot(range(5), d["coverage"], mk + "-", color=col, ms=7, label=f"{rel.display_model_name(fam)}: {legend}")
            if "worst_grade_coverage" in d and not d["worst_grade_coverage"].isna().all():
                ax.plot(range(5), d["worst_grade_coverage"], mk, color=col, ms=5, alpha=0.45)
        ax.axhline(0.9, color="#333333", ls="--", lw=1)
        ax.text(4.05, 0.905, "nominal 0.90", fontsize=8, va="bottom", ha="right")
        ax.set_xticks(range(5))
        ax.set_xticklabels([SHORT[t] for t in TGT], fontsize=8)
        ax.set_title(PROTOCOL_TITLES[p], fontsize=10)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=0.3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("coverage (line) / worst grade (faint)", fontsize=9)
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.suptitle("Measured coverage of 90% intervals on unseen groups (generated data, no external validation)", fontsize=11)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return Path(out)


if __name__ == "__main__":
    print("wrote", main())
