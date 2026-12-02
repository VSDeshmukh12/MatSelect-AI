"""
v2 PDF report: outputs/Material_Selection_Report_v2_GroupedValidation.pdf

Every number is read from outputs/v2_validation/validation_summary.json (via metrics_v2) or from original
read-only files; the summary's SHA-256 is printed on every page footer.  The original PDFs are not modified.

  python src/make_v2_report.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, SimpleDocTemplate, Spacer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_report as gr  # noqa: E402  (styles + table helper only; its own build is not run)
import input_validity as iv  # noqa: E402
import metrics_protocols as mp  # noqa: E402
import metrics_v2 as m2  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "outputs" / "Material_Selection_Report_v2_GroupedValidation.pdf"
FIG = m2.V2_DIR / "figures"
P, table = gr.P, gr.table
NICE = {t: m2.TARGET_SHORT[t] for t in m2.TARGETS}
LAB_COL = {"NO SKILL": "#f5c6cb", "VERY WEAK": "#f8d7da", "WEAK": "#fff3cd", "MODEST": "#e2f0d9"}
FAM_ORDER = ["MeanBaseline", "Ridge", "RandomForest", "GradientBoosting", "ANN_MLP", "ExtraTrees", "Ridge_tuned",
             "RandomForest_tuned", "GradientBoosting_tuned", "ExtraTrees_tuned", "ANN_MLP_scaledY_tuned"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def label_color(lab):
    return colors.HexColor(LAB_COL[lab.split(" (")[0]])


def r2_table(s, proto, with_ci):
    mt = m2.metrics_table(s)
    sub = mt[mt.protocol == proto]
    fams = [f for f in FAM_ORDER if f in set(sub.family)]
    head = ["Model", "Seeds"] + [NICE[t] for t in m2.TARGETS]
    rows, extra = [head], []
    for f in fams:
        d = sub[sub.family == f].set_index("target")
        row = [f, str(int(d["n_seeds"].iloc[0]))]
        for j, t in enumerate(m2.TARGETS):
            r = d.loc[t]
            row.append(f"{r.R2:.2f} [{r.R2_ci_lo:.2f}, {r.R2_ci_hi:.2f}]" if with_ci else f"{r.R2:.2f} ± {r.R2_sd:.2f}")
            extra.append(("BACKGROUND", (2 + j, len(rows)), (2 + j, len(rows)), label_color(r.reliability)))
        rows.append(row)
    w = [1.5] + [0.55] + [1.05] * 5
    return table(rows, [x * inch for x in w], extra=extra)


def build_story():
    s = m2.load_summary()
    env = s["env"]
    orig = mp.load_original()
    story = []
    # ---------------------------------------------------------------- title
    story.append(P("AI-Based Intelligent Material Selection and Mechanical Property Prediction System", "H1c"))
    story.append(P("Engineering Analysis Report - v2: grouped validation, nested tuning, leave-category-out and "
                   "calibrated-by-grade uncertainty", "Heading2"))
    story.append(P("<b>Read first.</b> Every figure in this report comes from a <b>synthetic, reference-informed dataset</b> "
                   "(1000 generated records, 24 material grades, 6 categories). None of the validation protocols below is external or "
                   "real-world validation; the results do <b>not</b> show how accurately these models would predict measured "
                   "properties of real materials. Whenever a number looks encouraging, check the confidence interval and the "
                   "training-mean baseline next to it.", "Warn"))
    story.append(P(f"Source of all metrics: <font face='Courier'>outputs/v2_validation/validation_summary.json</font> "
                   f"(SHA-256 <font face='Courier'>{m2.summary_sha256()}</font>); Python {env['python']}, scikit-learn "
                   f"{env['sklearn']}; dataset SHA-256 <font face='Courier'>{env['dataset_sha256'][:16]}...</font> "
                   "(unchanged).", "Small"))

    # ---------------------------------------------------------------- 1 what was done
    story.append(P("1. What this revision adds", "H2c"))
    for b in [
        "<b>Leakage-safe grade-wise validation</b> (group = Material_Name): encoders, scaler, tuning and models see only training grades.",
        "<b>Leave-category-out validation</b> (new): an entire material class (e.g. all polymers) is held out. Two variants: the "
        "category feature removed, or kept with the held-out class coded 'unknown' (what the original pipeline would do).",
        "<b>Nested grouped-CV tuning</b> (new): small hyper-parameter grids are scored by an inner grouped CV that mimics the outer "
        "protocol; the outer held-out groups never influence the choice. Original configurations are always in the grid.",
        "<b>Grade-grouped conformal 90% intervals</b> (new): half-widths come from residuals of models that never saw the grade; "
        "measured coverage on held-out grades and categories is reported (including the worst single grade).",
        "<b>Reliability reporting</b>: cluster-bootstrap (over whole grades) 95% CIs of R2 and paired win probabilities instead of "
        "point-estimate rankings.",
        "<b>Dashboard input-range warning fixed</b> (Section 2) and dashboard/figures/PDF now read one metrics file.",
    ]:
        story.append(P("&bull; " + b, "Small"))

    # ---------------------------------------------------------------- 2 audit / Alloy
    story.append(P("2. Audit findings that drove the changes", "H2c"))
    df = pd.read_csv(ROOT / "data" / "materials_dataset.csv")
    old_defaults = dict(Density_g_cm3=2.7, Melting_Point_C=650, Max_Service_Temp_C=200, Cost_USD_per_kg=3.0,
                        Machinability_Index_1to10=7.0, Sustainability_Score_0to100=60)
    rows = [["Category", "Old default inputs outside category range (features)", "v2: start from a real grade -> warnings"]]
    for cat in sorted(df.Material_Category.unique()):
        sub = df[df.Material_Category == cat]
        n_old = sum(v < sub[c].min() or v > sub[c].max() for c, v in old_defaults.items())
        g0 = iv.grades_in_category(df, cat)[0]
        chk = iv.check_input(df, cat, iv.grade_defaults(df, g0), *iv.grade_categorical(df, g0))
        rows.append([cat, f"{n_old} of 6", f"{len(chk.messages())} (start grade: {g0})"])
    story.append(P("<b>A1 - Alloy (and other) input-range warnings.</b> The old check compared inputs with the min/max of the whole "
                   "<i>category</i>. 'Alloy' mixes Brass, Inconel 625, stainless steels and Ti-6Al-4V (density 4.4-8.7 g/cm3), and the "
                   "default sliders (aluminium-like: 2.7 g/cm3, 650 C) lay outside it, so the default Alloy input always warned; "
                   "meanwhile a combination inside the category box but near no real grade passed silently, and corrosion "
                   "resistance / recyclability (constant within every grade) were never checked. v2 starts the sliders from a "
                   "real grade and reports (i) outside-category-range features with the observed range, (ii) unobserved "
                   "corrosion/recyclability pairs, (iii) combinations inside no single grade's range, (iv) distance to the nearest "
                   "training row. Warnings are never suppressed.", "Small"))
    story.append(table(rows, [1.4 * inch, 3.0 * inch, 2.6 * inch]))
    story.append(Spacer(1, 4))
    story.append(P("<b>A2 - Environment.</b> The saved GradientBoosting pickle cannot be loaded with scikit-learn 1.9.1 "
                   "('No module named _loss'); it loads under the pinned 1.8.0. All v2 results were produced under "
                   f"scikit-learn {env['sklearn']}. <b>A3 - Stale text.</b> The dashboard and Phase-2 PDF said that tuning and "
                   "leave-category-out had not been done; the dashboard text is updated, and the Phase-2 PDF is retained as a "
                   "historical document. <b>A4 - Uncertainty.</b> The only interval was an uncalibrated RF tree band (Phase 2 measured "
                   "grade-wise coverage 0.37-0.47 against a nominal 0.90).", "Small"))
    story.append(PageBreak())

    # ---------------------------------------------------------------- 3 protocols
    story.append(P("3. Validation protocols", "H2c"))
    rows = [["Protocol", "What is held out", "Used for"],
            ["Original random 80/20 split (historical)", "random rows; all 24 grades also in training (200/200 test rows)",
             "Historical baseline only; leakage-prone"],
            ["Random 6-fold (comparison)", "random rows", "Isolates the effect of the split on the same code"],
            ["Grade-wise 6-fold (primary)", "4 whole grades per fold; seeds 42-46 (tuned: 42-43)",
             "Unseen-grade performance"],
            ["Grade-wise LOGO", "1 grade per fold (24 folds)", "Second view of unseen-grade performance"],
            ["Leave-category-out, no category feature", "1 whole category per fold (6 folds)",
             "Unseen-material-class performance"],
            ["Leave-category-out, category = unknown", "same folds; held-out rows get code -1", "What the original pipeline does"]]
    story.append(table(rows, [2.2 * inch, 2.9 * inch, 1.9 * inch]))
    story.append(P("Nested tuning: inside every outer training set an inner grouped CV (4 folds of unseen grades, or "
                   "leave-one-category-out for the category protocols) scores each grid entry by the mean over the five "
                   "targets of R2 clipped at -1; ties go to the original configuration. The conformal half-width is the "
                   "finite-sample 90% quantile of the absolute inner out-of-fold residuals.", "Small"))

    # ---------------------------------------------------------------- 4 headline
    story.append(P("4. Headline comparison (grade-wise 6-fold)", "H2c"))
    hc = m2.headline_comparison(s)
    rows = [["Property", "Historical random-split R2 (best, leaky)", "Grade-wise R2, best ORIGINAL model",
             "Grade-wise R2, best nested-TUNED model", "Change", "Training-mean baseline R2"]]
    for _, r in hc.iterrows():
        rows.append([NICE[r.target], f"{r.historical_random_split_R2_best:.3f}",
                     f"{r.gradewise_R2_best_original_model:.3f} ({r.best_original_model})",
                     f"{r.gradewise_R2_best_tuned_model:.3f} ({r.best_tuned_model})",
                     f"{r.delta_tuned_minus_original:+.3f}", f"{r.mean_baseline_R2:.3f}"])
    story.append(table(rows, [0.9 * inch, 1.1 * inch, 1.7 * inch, 1.9 * inch, 0.6 * inch, 0.8 * inch]))
    pt = s.get("paired_tuned_vs_default", {}).get("grade_6fold", {})
    if pt:
        r2 = [["Tuned vs original (same folds)", *[NICE[t] for t in m2.TARGETS]]]
        for k, v in pt.items():
            r2.append([k] + [f"{v[t]['delta_R2']:+.3f} (P={v[t]['win_prob_tuned']:.2f})" for t in m2.TARGETS])
        story.append(Spacer(1, 4))
        story.append(P("Paired comparison: mean R2 difference and the share of grade-bootstrap resamples in which the tuned model "
                       "beats its original-configuration counterpart (P). P near 0.5 = no demonstrated difference; "
                       "P &gt;= 0.95 would be 'clearly better'. The MLP variant also standardises the targets, so its "
                       "difference mixes tuning with that preprocessing change.", "Small"))
        story.append(table(r2, [2.0 * inch] + [1.0 * inch] * 5))
    story.append(PageBreak())

    # ---------------------------------------------------------------- 5 protocol tables
    story.append(P("5. R2 by protocol and model (cell colour = reliability label)", "H2c"))
    story.append(P(f"Labels: {mp.WEAK_R2_TIERS} (descriptive conventions, not tests). Brackets = 95% grade-bootstrap CI of the "
                   "first seed's pooled out-of-fold R2; '±' = SD over seeds. Negative R2 = worse than predicting the training mean.",
                   "Small"))
    for proto, ci in [("grade_6fold", True), ("grade_LOGO", True), ("category_LOCO_nocat", True),
                      ("category_LOCO_unkcat", True), ("random_6fold", False)]:
        if proto not in s["protocols"]:
            continue
        story.append(P(f"<b>{m2.PROTOCOL_SHORT[proto]}</b>" + (" - comparison arm, not evidence for unseen grades"
                                                               if proto == "random_6fold" else ""), "Small"))
        story.append(r2_table(s, proto, ci))
        story.append(Spacer(1, 6))
    story.append(PageBreak())

    # ---------------------------------------------------------------- 6 selection
    story.append(P("6. Model selection (EMSI, formula unchanged) on nested grade-wise metrics", "H2c"))
    e = m2.emsi_selection("grade_6fold", s)
    rows = [["Property", "Selected", "Runner-up", "R2 [95% CI]", "Reliability", "P(winner > runner-up)"]]
    extra = []
    for t, v in e["properties"].items():
        rows.append([NICE[t], v["selected_family"], v["runner_up"], f"{v['R2']:.2f} [{v['R2_ci'][0]:.2f}, {v['R2_ci'][1]:.2f}]",
                     v["reliability"], "n/a" if v["win_prob_vs_runner_up"] is None else f"{v['win_prob_vs_runner_up']:.2f}"])
        extra.append(("BACKGROUND", (4, len(rows) - 1), (4, len(rows) - 1), label_color(v["reliability"])))
    story.append(table(rows, [0.9 * inch, 1.6 * inch, 1.6 * inch, 1.2 * inch, 1.0 * inch, 0.8 * inch], extra=extra))
    n_dec = sum(v["decisive"] for v in e["properties"].values())
    story.append(P(f"The winner beats the runner-up in at least 95% of grade-bootstrap resamples for {n_dec} of 5 properties. "
                   "Where P is near 0.5 the choice between models is arbitrary on these 24 grades. EMSI selects the least-bad "
                   "model, not a good one.", "Small"))

    # ---------------------------------------------------------------- 7 intervals
    story.append(P("7. Uncertainty: measured coverage of 90% intervals", "H2c"))
    ct = m2.conformal_table(s)
    for proto in ["grade_6fold", "category_LOCO_nocat"]:
        sub = ct[(ct.protocol == proto) & (ct.family.isin(m2.SELECTION_FAMILIES + ["RandomForest"]))]
        if sub.empty:
            continue
        story.append(P(f"<b>{m2.PROTOCOL_SHORT[proto]}</b>", "Small"))
        rows = [["Interval / model"] + [f"{NICE[t]} (cov | width/SD)" for t in m2.TARGETS]]
        for (fam, ivl), d in sub.groupby(["family", "interval"], sort=False):
            d = d.set_index("target")
            rows.append([f"{ivl.split(' (')[0]} / {fam}"] + [
                (f"{d.loc[t, 'coverage']:.2f} | {d.loc[t, 'width_over_target_sd']:.2f}" if "width_over_target_sd" in d and
                 not pd.isna(d.loc[t, "width_over_target_sd"]) else f"{d.loc[t, 'coverage']:.2f}") for t in m2.TARGETS])
        story.append(table(rows, [2.0 * inch] + [1.0 * inch] * 5))
        w = sub[sub.interval.str.startswith("grade")]
        if not w.empty:
            wmin = w.groupby("target")["worst_grade_coverage"].min().reindex(m2.TARGETS)
            story.append(P("Worst single-grade coverage among the conformal models: " + ", ".join(
                f"{NICE[t]} {wmin[t]:.2f}" for t in m2.TARGETS) + ".", "Small"))
        story.append(Spacer(1, 6))
    story.append(P("Coverage is averaged over all held-out rows; it is <b>not</b> uniform across grades. 'width/SD' is the mean "
                   "interval width divided by the target's standard deviation (1.0 = as wide as the spread of the data). Intervals "
                   "that reach 90% only by being wide carry little information. For new material categories the conformal "
                   "guarantee does not apply; see the leave-category-out block.", "Small"))
    story.append(PageBreak())

    # ---------------------------------------------------------------- 8 figures
    story.append(P("8. Figures (drawn from the same summary file)", "H2c"))
    for fn in ["fig_v2_r2_by_protocol.png", "fig_v2_tuned_vs_default.png", "fig_v2_interval_coverage.png"]:
        if (FIG / fn).exists():
            from reportlab.lib.utils import ImageReader
            iw, ih = ImageReader(str(FIG / fn)).getSize()
            w = 7.0 * inch
            story.append(Image(str(FIG / fn), width=w, height=w * ih / iw))
            story.append(Spacer(1, 6))

    # ---------------------------------------------------------------- 9 reproduction check
    story.append(P("9. Consistency with earlier phases", "H2c"))
    ph1 = mp.load_grouped(mp.PROTOCOL_GROUPED)
    diffs = []
    for m in mp.MODELS:
        for t in mp.TARGETS:
            diffs.append(abs(ph1[m][t]["R2"] - s["protocols"]["grade_6fold"]["results"][m]["summary"][t]["R2"]["mean"]))
    story.append(P("The three original-configuration models were re-run under the same grade-wise 6-fold harness (seeds 42-46). "
                   f"Largest absolute difference in R2 versus the Phase-1 file (scikit-learn 1.9.1) is {max(diffs):.3f} "
                   f"(median {np.median(diffs):.3f}); the two files differ only by library version. Phase-2 files are untouched. "
                   "The original random-split metrics (model_metrics.json) are historical and are shown only for comparison.",
                   "Small"))

    # ---------------------------------------------------------------- 10 limitations
    story.append(P("10. Limitations", "H2c"))
    for b in [
        "<b>Synthetic data</b>: scores measure how well models learn the generator's structure. No external or real-world validation; "
        "documented dataset anomalies (e.g. yield for brittle ceramics, mixed hardness scales, fatigue &gt; yield in 49 rows) are unrepaired.",
        "<b>24 grades / 6 categories</b>: bootstrap CIs are wide; rows within a grade are not independent samples; leave-category-out "
        "has only 6 folds with 3-5 grades each.",
        "<b>Corrosion resistance and recyclability are constant within every grade</b>, so together with category they nearly "
        "identify the grade; models partly look grades up.",
        "<b>Tuning</b> uses small grids and a single selection score; gains over the original settings must be read against the "
        "paired win probabilities, not the point differences.",
        "<b>Conformal intervals</b> are marginal (average) 90% intervals with constant width per property; coverage varies by grade and "
        "fails for new categories. They exclude real-world measurement scatter.",
        "<b>Final v2 models</b> (models_v2/) are fit on all 1000 rows and have no held-out score of their own; the nested CV is their "
        "expected-performance estimate.",
        "<b>Thermal conductivity</b> remains the weakest target; do not use its predictions for engineering decisions.",
    ]:
        story.append(P("&bull; " + b, "Small"))
    return story


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 6.5)
    canvas.drawString(0.6 * inch, 0.35 * inch, f"v2 report | metrics source validation_summary.json sha256 {m2.summary_sha256()[:20]}... | "
                      "synthetic data, not externally validated")
    canvas.drawRightString(letter[0] - 0.6 * inch, 0.35 * inch, f"page {doc.page}")
    canvas.restoreState()


def main():
    doc = SimpleDocTemplate(str(OUT_PDF), pagesize=letter, topMargin=0.6 * inch, bottomMargin=0.65 * inch,
                            leftMargin=0.6 * inch, rightMargin=0.6 * inch,
                            title="Material Selection Report v2 - grouped validation")
    doc.build(build_story(), onFirstPage=_footer, onLaterPages=_footer)
    print("Report generated:", OUT_PDF)


if __name__ == "__main__":
    main()
