"""
Phase 2 - figures that show BOTH validation protocols (writes NEW files only, into
outputs/grouped_validation/; the original plot_*.png / Fig*.png files are untouched).

  plot_r2_protocol_comparison.png : R2 by model and property, original random split vs grade-wise 6-fold
                                    (y-axis NOT truncated: negative R2 is visible; error bars = SD over repeats)
  plot_uncertainty_coverage.png   : empirical coverage of the RF 5-95 tree band vs the nominal 90%
                                    (only if outputs/grouped_validation/uncertainty_coverage.json exists)

Colours: Okabe-Ito colour-blind-safe set, fixed model order (RF, GB, MLP).
Run from project root: python src/make_grouped_plots.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_protocols as mp  # noqa: E402

OUT = mp.ROOT / "outputs" / "grouped_validation"
COLORS = {"RandomForest": "#0072B2", "GradientBoosting": "#E69F00", "ANN_MLP": "#009E73"}
SHORT = {"Tensile_Strength_MPa": "Tensile", "Yield_Strength_MPa": "Yield", "Hardness_HB": "Hardness",
         "Fatigue_Strength_MPa": "Fatigue", "Thermal_Conductivity_W_mK": "Thermal\nconductivity"}


def r2_protocol_figure():
    orig, grp = mp.load_original(), mp.load_grouped(mp.PROTOCOL_GROUPED)
    base = mp.load_baseline()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    x = np.arange(len(mp.TARGETS)); w = 0.26
    panels = [("Original random row-wise split\n(historical; every test grade also in training)", orig, False),
              ("Grade-wise 6-fold validation\n(whole grades held out; mean ± SD over 5 repeats)", grp, True)]
    for ax, (title, data, err) in zip(axes, panels):
        for i, m in enumerate(mp.MODELS):
            v = [data[m][t]["R2"] for t in mp.TARGETS]
            e = [data[m][t]["R2_std"] for t in mp.TARGETS] if err else None
            bars = ax.bar(x + (i - 1) * w, v, w, yerr=e, capsize=2, color=COLORS[m], label=m,
                          error_kw={"lw": 1, "ecolor": "#333333"})
            if err:  # label values (incl. negative) on the panel that matters
                for b, val, sd in zip(bars, v, e):
                    ax.text(b.get_x() + b.get_width() / 2, (val + sd + 0.02) if val >= 0 else (val - sd - 0.07),
                            f"{val:.2f}", ha="center", fontsize=7, color="#222222")
        ax.axhline(0, color="#222222", lw=0.9)
        ax.set_xticks(x); ax.set_xticklabels([SHORT[t] for t in mp.TARGETS], fontsize=8)
        ax.set_title(title, fontsize=9.5)
        ax.set_ylim(-0.3, 1.08); ax.grid(axis="y", color="#dddddd", lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("R²  (0 = predicts the training mean)")
    axes[1].plot([], [], ls="", label="")  # spacer
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[:3], l[:3], loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("R² by protocol - synthetic data; neither panel is external or real-world validation",
                 fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    p = OUT / "plot_r2_protocol_comparison.png"
    fig.savefig(p, dpi=170); plt.close(fig)
    return p


def coverage_figure():
    f = OUT / "uncertainty_coverage.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(mp.TARGETS)); w = 0.36
    for i, (arm, lab, c) in enumerate([("random_6fold", "Random row-wise 6-fold", "#56B4E9"),
                                       ("grouped_6fold", "Grade-wise 6-fold", "#D55E00")]):
        v = [d[arm][t]["coverage_mean"] for t in mp.TARGETS]
        e = [d[arm][t]["coverage_std"] for t in mp.TARGETS]
        bars = ax.bar(x + (i - 0.5) * w, v, w, yerr=e, capsize=2, color=c, label=lab,
                      error_kw={"lw": 1, "ecolor": "#333333"})
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.2f}", ha="center", fontsize=7.5)
    ax.axhline(d["nominal_coverage"], color="#222222", ls="--", lw=1)
    ax.text(len(mp.TARGETS) - 0.5, d["nominal_coverage"] + 0.012, "nominal 0.90", ha="right", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[t] for t in mp.TARGETS], fontsize=8)
    ax.set_ylim(0, 1.08); ax.set_ylabel("Fraction of true values inside the band")
    ax.set_title("Empirical coverage of the RF 5th-95th percentile tree band (uncalibrated)", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8, loc="lower left"); ax.grid(axis="y", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    p = OUT / "plot_uncertainty_coverage.png"
    fig.savefig(p, dpi=170); plt.close(fig)
    return p


if __name__ == "__main__":
    print("wrote", r2_protocol_figure())
    print("wrote", coverage_figure())
