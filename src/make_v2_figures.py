"""
v2 figures, drawn ONLY from outputs/v2_validation/validation_summary.json (no hard-coded numbers).
Writes outputs/v2_validation/figures/*.png and FIGURE_PROVENANCE_V2.json (records the summary SHA-256).
Original figures (outputs/Fig*.png, plot_*.png) are not modified.

  python src/make_v2_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_v2 as m2  # noqa: E402

FIG_DIR = m2.V2_DIR / "figures"
PAL = {"RandomForest": "#4c78a8", "GradientBoosting": "#f58518", "ANN_MLP": "#54a24b", "ExtraTrees": "#b279a2",
       "MeanBaseline": "#7f7f7f"}
TGT = m2.TARGETS


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)


def fig_by_protocol(s):
    protos = [p for p in ["random_6fold", "grade_6fold", "grade_LOGO", "category_LOCO_nocat"] if p in s["protocols"]]
    fams = ["RandomForest", "GradientBoosting", "ANN_MLP"]
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.2), sharey=False)
    w = 0.26
    for ax, t in zip(axes, TGT):
        for j, f in enumerate(fams):
            vals = [s["protocols"][p]["results"][f]["summary"][t]["R2"]["mean"] for p in protos]
            sds = [s["protocols"][p]["results"][f]["summary"][t]["R2"]["std"] for p in protos]
            ax.bar(np.arange(len(protos)) + (j - 1) * w, vals, w, yerr=sds, color=PAL[f], label=f, capsize=2,
                   error_kw={"lw": 0.8})
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_xticks(range(len(protos)))
        ax.set_xticklabels(["random\n(leaky)", "grade\n6-fold", "grade\nLOGO", "category\nLOCO"][:len(protos)], fontsize=8)
        ax.set_title(m2.TARGET_SHORT[t], fontsize=10)
        _style(ax)
    axes[0].set_ylabel("R2 (pooled out-of-fold; bars +-SD over seeds)")
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("R2 of the original-configuration models by validation protocol (synthetic data; negative = worse than the mean)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v2_r2_by_protocol.png", dpi=150)
    plt.close(fig)


def fig_tuned_vs_default(s):
    g = s["protocols"]["grade_6fold"]["results"]
    pairs = [("RandomForest", "RandomForest_tuned"), ("GradientBoosting", "GradientBoosting_tuned"),
             ("ExtraTrees", "ExtraTrees_tuned"), ("ANN_MLP", "ANN_MLP_scaledY_tuned"), ("Ridge", "Ridge_tuned")]
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.2))
    for ax, t in zip(axes, TGT):
        for i, (d, tu) in enumerate(pairs):
            for k, (fam, mk) in enumerate([(d, "o"), (tu, "s")]):
                m = g[fam]["summary"][t]["R2"]
                ax.errorbar(i + (k - 0.5) * 0.28, m["mean"], yerr=m["std"], fmt=mk, color="#4c78a8" if k == 0 else "#e45756",
                            capsize=3, ms=6, label=("original configuration" if k == 0 else "nested-tuned") if i == 0 else None)
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_xticks(range(len(pairs)))
        ax.set_xticklabels(["RF", "GB", "ET", "MLP", "Ridge"], fontsize=8)
        ax.set_title(m2.TARGET_SHORT[t], fontsize=10)
        _style(ax)
    axes[0].set_ylabel("grade-wise 6-fold R2 (mean, +-SD over seeds)")
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("Nested-tuned vs original configuration, grade-wise 6-fold (MLP 'tuned' also standardises the targets). "
                 "Overlapping bars = no demonstrated gain", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v2_tuned_vs_default.png", dpi=150)
    plt.close(fig)


def fig_coverage(s):
    ct = m2.conformal_table(s)
    protos = [p for p in ["grade_6fold", "category_LOCO_nocat"] if p in ct.protocol.unique()]
    fig, axes = plt.subplots(1, len(protos), figsize=(6.5 * len(protos), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, protos):
        sub = ct[ct.protocol == p]
        series = [("RandomForest_tuned", "grade-grouped conformal 90%", "#4c78a8", "o"),
                  ("GradientBoosting_tuned", "grade-grouped conformal 90%", "#f58518", "o"),
                  ("RandomForest", "RF tree 5-95 band (original, uncalibrated)", "#b0b0b0", "x")]
        for fam, iv_, col, mk in series:
            d = sub[(sub.family == fam) & (sub.interval == iv_)].set_index("target").reindex(TGT)
            if d["coverage"].isna().all():
                continue
            ax.plot(range(5), d["coverage"], mk + "-", color=col, ms=7, label=f"{fam} / " + ("conformal" if iv_.startswith("grade") else "RF tree band"))
            if "worst_grade_coverage" in d and not d["worst_grade_coverage"].isna().all():
                ax.plot(range(5), d["worst_grade_coverage"], mk, color=col, ms=5, alpha=0.45)
        ax.axhline(0.9, color="#333333", ls="--", lw=1)
        ax.text(4.05, 0.905, "nominal 0.90", fontsize=8, va="bottom", ha="right")
        ax.set_xticks(range(5))
        ax.set_xticklabels([m2.TARGET_SHORT[t] for t in TGT], fontsize=8)
        ax.set_title(m2.PROTOCOL_SHORT[p], fontsize=10)
        ax.set_ylim(0, 1.02)
        _style(ax)
    axes[0].set_ylabel("coverage (line) / worst grade (faint)", fontsize=9)
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.suptitle("Measured coverage of 90% intervals on unseen groups (synthetic data)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v2_interval_coverage.png", dpi=150)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    s = m2.load_summary()
    fig_by_protocol(s)
    fig_tuned_vs_default(s)
    fig_coverage(s)
    prov = {"source": "outputs/v2_validation/validation_summary.json", "source_sha256": m2.summary_sha256(),
            "figures": ["fig_v2_r2_by_protocol.png", "fig_v2_tuned_vs_default.png", "fig_v2_interval_coverage.png"],
            "note": "All plotted values are read from the source file; no hard-coded numbers. Synthetic data."}
    (FIG_DIR / "FIGURE_PROVENANCE_V2.json").write_text(json.dumps(prov, indent=2))
    print("wrote figures to", FIG_DIR)


if __name__ == "__main__":
    main()
