"""
Clean engineering PDF: outputs/phase2a/Material_Selection_Report_Grouped_Validation.pdf  (NEW file).

A user-facing replacement for the dashboard's two earlier PDF downloads. Same sources, nothing recomputed, nothing
retrained: every number is read from the stored validation summary (via metrics_v2) or from read-only project files.
Differences from the earlier engineering PDF: user-facing model names; no row-wise random-split results or
figures (they are summarised in words as grade leakage, not reported as performance); no internal file names,
version labels or development-phase wording; the figures used are the clean Phase 2A figures; the data are described as
generated (simulated), reference-informed and not externally validated. The earlier PDFs are not modified.

  python src/make_clean_report.py
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, PageBreak, SimpleDocTemplate, Spacer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_report as gr  # noqa: E402  (styles + table helper only; its own build is not run)
import input_validity as iv  # noqa: E402
import metrics_protocols as mp  # noqa: E402
import metrics_v2 as m2  # noqa: E402
import prediction_reliability as rel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "outputs" / "phase2a" / "Material_Selection_Report_Grouped_Validation.pdf"
FIG_NEW = ROOT / "outputs" / "phase2a"
FIG_ORIG = m2.V2_DIR / "figures"
P, table = gr.P, gr.table
D = rel.display_model_name
NICE = {t: m2.TARGET_SHORT[t] for t in m2.TARGETS}
LAB_COL = {"NO SKILL": "#f5c6cb", "VERY WEAK": "#f8d7da", "WEAK": "#fff3cd", "MODEST": "#e2f0d9"}
FAM_ORDER = ["MeanBaseline", "Ridge", "RandomForest", "GradientBoosting", "ANN_MLP", "ExtraTrees", "Ridge_tuned",
             "RandomForest_tuned", "GradientBoosting_tuned", "ExtraTrees_tuned", "ANN_MLP_scaledY_tuned"]
PROTOCOL_TABLES = ["grade_6fold", "grade_LOGO", "category_LOCO_nocat", "category_LOCO_unkcat"]   # grade/category-wise only
PROTO_NAME = {k: v for k, v in m2.PROTOCOL_SHORT.items() if k in PROTOCOL_TABLES}
INTERVAL_NAME = {"grade-grouped conformal 90%": "grade-grouped conformal 90% interval",
                 "RF tree 5-95 band (original, uncalibrated)": "raw tree-percentile band (uncalibrated)"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def label_color(lab):
    return colors.HexColor(LAB_COL[lab.split(" (")[0]])


def r2_table(s, proto):
    mt = m2.metrics_table(s)
    sub = mt[mt.protocol == proto]
    fams = [f for f in FAM_ORDER if f in set(sub.family)]
    rows, extra = [["Model", "Runs"] + [NICE[t] for t in m2.TARGETS]], []
    for f in fams:
        d = sub[sub.family == f].set_index("target")
        row = [D(f), str(int(d["n_seeds"].iloc[0]))]            # runs stored for THIS model under THIS protocol
        for j, t in enumerate(m2.TARGETS):
            r = d.loc[t]
            row.append(f"{r.R2:.2f} [{r.R2_ci_lo:.2f}, {r.R2_ci_hi:.2f}]")
            extra.append(("BACKGROUND", (2 + j, len(rows)), (2 + j, len(rows)), label_color(r.reliability)))
        rows.append(row)
    return table(rows, [x * inch for x in [1.9] + [0.45] + [0.95] * 5], extra=extra)


def build_story():
    s = m2.load_summary()
    env = s["env"]
    story = []
    # ---------------------------------------------------------------- title
    story.append(P("AI-Based Intelligent Material Selection and Mechanical Property Prediction System", "H1c"))
    story.append(P("Engineering Analysis Report - grouped validation, nested tuning, leave-category-out validation and "
                   "grade-calibrated uncertainty", "Heading2"))
    story.append(P("<b>Read first.</b> Every figure in this report comes from a <b>generated (simulated), reference-informed "
                   "dataset</b> (1000 generated records, 24 material grades, 6 categories). None of the validation protocols below is "
                   "external or experimental validation; the results do <b>not</b> show how accurately these models would predict "
                   "measured properties of real materials. Whenever a number looks encouraging, check the confidence interval and "
                   "the training-mean baseline next to it.", "Warn"))
    story.append(P(f"Source of all metrics: the stored validation summary (SHA-256 <font face='Courier'>{m2.summary_sha256()}</font>); "
                   f"Python {env['python']}, scikit-learn {env['sklearn']}; dataset SHA-256 "
                   f"<font face='Courier'>{env['dataset_sha256'][:16]}...</font> (unchanged).", "Small"))

    # ---------------------------------------------------------------- 1 what was done
    story.append(P("1. What this report covers", "H2c"))
    for b in [
        "<b>Leakage-safe grade-wise validation</b> (group = material grade): encoders, scaler, tuning and models see only training grades.",
        "<b>Leave-category-out validation</b>: an entire material class (e.g. all polymers) is held out. Two variants: the "
        "category feature removed, or kept with the held-out class coded 'unknown' (what the original pipeline would do).",
        "<b>Nested grouped-CV tuning</b>: small hyper-parameter grids are scored by an inner grouped CV that mimics the outer "
        "protocol; the outer held-out groups never influence the choice. Original configurations are always in the grid.",
        "<b>Grade-grouped conformal 90% intervals</b>: half-widths come from residuals of models that never saw the grade; "
        "measured coverage on held-out grades and categories is reported (including the worst single grade).",
        "<b>Reliability reporting</b>: cluster-bootstrap (over whole grades) 95% CIs of R2 and paired win probabilities instead of "
        "point-estimate rankings. No model is established as statistically best.",
    ]:
        story.append(P("&bull; " + b, "Small"))

    # ---------------------------------------------------------------- 2 audit / input ranges
    story.append(P("2. Input-range check", "H2c"))
    df = pd.read_csv(ROOT / "data" / "materials_dataset.csv")
    old_defaults = dict(Density_g_cm3=2.7, Melting_Point_C=650, Max_Service_Temp_C=200, Cost_USD_per_kg=3.0,
                        Machinability_Index_1to10=7.0, Sustainability_Score_0to100=60)
    rows = [["Category", "Old default inputs outside the category range (features)", "Warnings when starting from a real grade"]]
    for cat in sorted(df.Material_Category.unique()):
        sub = df[df.Material_Category == cat]
        n_old = sum(v < sub[c].min() or v > sub[c].max() for c, v in old_defaults.items())
        g0 = iv.grades_in_category(df, cat)[0]
        chk = iv.check_input(df, cat, iv.grade_defaults(df, g0), *iv.grade_categorical(df, g0))
        rows.append([cat, f"{n_old} of 6", f"{len(chk.messages())} (start grade: {g0})"])
    story.append(P("<b>Alloy (and other) input-range warnings.</b> The old check compared inputs with the min/max of the whole "
                   "<i>category</i>. 'Alloy' mixes Brass, Inconel 625, stainless steels and Ti-6Al-4V (density 4.4-8.7 g/cm3), and the "
                   "default sliders (aluminium-like: 2.7 g/cm3, 650 C) lay outside it, so the default Alloy input always warned; "
                   "meanwhile a combination inside the category box but near no real grade passed silently, and corrosion "
                   "resistance / recyclability (constant within every grade) were never checked. The revised check starts the sliders "
                   "from a real grade and reports (i) outside-category-range features with the observed range, (ii) unobserved "
                   "corrosion/recyclability pairs, (iii) combinations inside no single grade's range, (iv) distance to the nearest "
                   "training row. Warnings are never suppressed.", "Small"))
    story.append(table(rows, [1.4 * inch, 3.0 * inch, 2.6 * inch]))
    story.append(Spacer(1, 4))
    story.append(P("<b>Environment.</b> The saved Gradient Boosting model cannot be loaded with scikit-learn 1.9.1 "
                   "('No module named _loss'); it loads under the pinned 1.8.0. All results here were produced under "
                   f"scikit-learn {env['sklearn']}. <b>Uncertainty.</b> The only interval offered originally was an uncalibrated "
                   "Random Forest tree-percentile band; its measured grade-wise coverage is far below the nominal 0.90 (Section 7).",
                   "Small"))
    story.append(PageBreak())

    # ---------------------------------------------------------------- 3 protocols
    story.append(P("3. Validation protocols", "H2c"))
    rows = [["Protocol", "What is held out", "Used for"],
            ["Grade-wise 6-fold (primary)", "4 whole grades per fold; repeated random grade-to-fold assignments (runs per model are "
             "listed in the tables)", "Unseen-grade performance"],
            ["Grade-wise leave-one-grade-out", "1 grade per fold (24 folds); single run", "Second view of unseen-grade performance"],
            ["Leave-category-out, no category feature", "1 whole category per fold (6 folds); single run",
             "Unseen-material-class performance"],
            ["Leave-category-out, category = unknown", "same folds; held-out rows get code -1; single run",
             "What the original pipeline does"]]
    story.append(table(rows, [2.2 * inch, 3.2 * inch, 1.6 * inch]))
    story.append(P("<b>Row-wise random splits are not reported.</b> Earlier evaluations split rows at random, so every one of the 24 "
                   "grades appeared in both the training and the test data (grade leakage). Their scores measure how well a model "
                   "recognises grades it was trained on, not how it handles unseen materials, and they must not be quoted as "
                   "accuracy. They remain only in the technical records.", "Small"))
    story.append(P("Nested tuning: inside every outer training set an inner grouped CV (4 folds of unseen grades, or "
                   "leave-one-category-out for the category protocols) scores each grid entry by the mean over the five "
                   "targets of R2 clipped at -1; ties go to the original configuration. The conformal half-width is the "
                   "finite-sample 90% quantile of the absolute inner out-of-fold residuals. A protocol with a single run has no "
                   "run-to-run range or standard deviation, and none is shown.", "Small"))

    # ---------------------------------------------------------------- 4 headline
    story.append(P("4. Headline comparison (grade-wise 6-fold)", "H2c"))
    g6 = s["protocols"]["grade_6fold"]["results"]
    hc = m2.headline_comparison(s)
    rows = [["Property", "Grade-wise R2, best ORIGINAL model (runs)", "Grade-wise R2, best tuned model (runs)", "Change",
             "Training-mean baseline R2"]]
    for _, r in hc.iterrows():
        rows.append([NICE[r.target],
                     f"{r.gradewise_R2_best_original_model:.3f} - {D(r.best_original_model)} ({len(g6[r.best_original_model]['seeds'])})",
                     f"{r.gradewise_R2_best_tuned_model:.3f} - {D(r.best_tuned_model)} ({len(g6[r.best_tuned_model]['seeds'])})",
                     f"{r.delta_tuned_minus_original:+.3f}", f"{r.mean_baseline_R2:.3f}"])
    story.append(table(rows, [0.9 * inch, 2.3 * inch, 2.4 * inch, 0.6 * inch, 0.8 * inch]))
    pt = s.get("paired_tuned_vs_default", {}).get("grade_6fold", {})
    if pt:
        r2 = [["Tuned vs original (same folds)", *[NICE[t] for t in m2.TARGETS]]]
        for k, v in pt.items():
            a, b = (x.strip() for x in k.split(" vs "))
            r2.append([f"{D(a)} vs {D(b)}"] + [f"{v[t]['delta_R2']:+.3f} (P={v[t]['win_prob_tuned']:.2f})" for t in m2.TARGETS])
        story.append(Spacer(1, 4))
        story.append(P("Paired comparison: mean R2 difference and the share of grade-bootstrap resamples in which the tuned model "
                       "beats its original-configuration counterpart (P). P near 0.5 = no demonstrated difference; "
                       "P &gt;= 0.95 would be 'clearly better'. The neural-network variant also standardises the targets, so its "
                       "difference mixes tuning with that preprocessing change.", "Small"))
        story.append(table(r2, [2.6 * inch] + [0.88 * inch] * 5))
    story.append(PageBreak())

    # ---------------------------------------------------------------- 5 protocol tables
    story.append(P("5. R2 by protocol and model (cell colour = reliability label)", "H2c"))
    story.append(P(f"Labels: {mp.WEAK_R2_TIERS} (descriptive conventions, not tests). Brackets = 95% grade-bootstrap CI of the "
                   "first run's pooled out-of-fold R2. 'Runs' = number of stored runs of that model under that protocol. "
                   "Negative R2 = worse than predicting the training mean.", "Small"))
    for proto in PROTOCOL_TABLES:
        if proto in s["protocols"]:
            story.append(P(f"<b>{PROTO_NAME[proto]}</b>", "Small"))
            story.append(r2_table(s, proto))
            story.append(Spacer(1, 6))
    story.append(PageBreak())

    # ---------------------------------------------------------------- 6 default model per property
    story.append(P("6. Per-property default model (grade-wise 6-fold)", "H2c"))
    e = m2.emsi_selection("grade_6fold", s)
    rows = [["Property", "Default", "Runner-up", "R2 [95% CI]", "Reliability", "P(default > runner-up)"]]
    extra = []
    for t, v in e["properties"].items():
        rows.append([NICE[t], D(v["selected_family"]), D(v["runner_up"]), f"{v['R2']:.2f} [{v['R2_ci'][0]:.2f}, {v['R2_ci'][1]:.2f}]",
                     v["reliability"], "n/a" if v["win_prob_vs_runner_up"] is None else f"{v['win_prob_vs_runner_up']:.2f}"])
        extra.append(("BACKGROUND", (4, len(rows) - 1), (4, len(rows) - 1), label_color(v["reliability"])))
    story.append(table(rows, [0.9 * inch, 1.7 * inch, 1.7 * inch, 1.2 * inch, 0.9 * inch, 0.8 * inch], extra=extra))
    n_dec = sum(v["decisive"] for v in e["properties"].values())
    story.append(P(f"The default beats the runner-up in at least 95% of grade-bootstrap resamples for {n_dec} of 5 properties. "
                   "Where P is near 0.5 the choice between models is arbitrary on these 24 grades. The default is the least-bad "
                   "model, not a good one, and no model is established as statistically best.", "Small"))

    # ---------------------------------------------------------------- 7 intervals
    story.append(P("7. Uncertainty: measured coverage of 90% intervals", "H2c"))
    ct = m2.conformal_table(s)
    for proto in ["grade_6fold", "category_LOCO_nocat"]:
        sub = ct[(ct.protocol == proto) & (ct.family.isin(m2.SELECTION_FAMILIES + ["RandomForest"]))]
        if sub.empty:
            continue
        story.append(P(f"<b>{PROTO_NAME[proto]}</b>", "Small"))
        rows = [["Interval / model"] + [f"{NICE[t]} (cov | width/SD)" for t in m2.TARGETS]]
        for (fam, ivl), d in sub.groupby(["family", "interval"], sort=False):
            d = d.set_index("target")
            rows.append([f"{INTERVAL_NAME.get(ivl, ivl)} - {D(fam)}"] + [
                (f"{d.loc[t, 'coverage']:.2f} | {d.loc[t, 'width_over_target_sd']:.2f}" if "width_over_target_sd" in d and
                 not pd.isna(d.loc[t, "width_over_target_sd"]) else f"{d.loc[t, 'coverage']:.2f}") for t in m2.TARGETS])
        story.append(table(rows, [2.6 * inch] + [0.88 * inch] * 5))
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

    # ---------------------------------------------------------------- 8 figures
    story.append(P("8. Figures (drawn from the same stored results)", "H2c"))
    for path in [FIG_NEW / "fig_gradewise_r2.png", FIG_ORIG / "fig_v2_tuned_vs_default.png", FIG_NEW / "fig_interval_coverage.png"]:
        if path.exists():
            iw, ih = ImageReader(str(path)).getSize()
            w = 7.0 * inch
            story.append(Image(str(path), width=w, height=w * ih / iw))
            story.append(Spacer(1, 6))

    # ---------------------------------------------------------------- 9 limitations
    story.append(P("9. Limitations", "H2c"))
    for b in [
        "<b>Generated (simulated) data</b>: scores measure how well models learn the generator's structure. No external or "
        "experimental validation; documented dataset anomalies (e.g. yield for brittle ceramics, mixed hardness scales, fatigue &gt; "
        "yield in 49 rows) are unrepaired. Ceramic hardness values are on a different scale and dominate the hardness error.",
        "<b>24 grades / 6 categories</b>: bootstrap CIs are wide; rows within a grade are not independent samples; leave-category-out "
        "has only 6 folds with 3-5 grades each.",
        "<b>Corrosion resistance and recyclability are constant within every grade</b>, so together with category they nearly "
        "identify the grade; models partly look grades up.",
        "<b>Tuning</b> uses small grids and a single selection score; gains over the original settings must be read against the "
        "paired win probabilities, not the point differences.",
        "<b>Conformal intervals</b> are marginal (average) 90% intervals with constant width per property; coverage varies by grade and "
        "fails for new categories. They exclude real-world measurement scatter.",
        "<b>Final improved models</b> are fit on all 1000 rows and have no held-out score of their own; the nested CV is their "
        "expected-performance estimate.",
        "<b>Thermal conductivity</b> is experimental and unreliable; do not use its predictions for engineering decisions.",
    ]:
        story.append(P("&bull; " + b, "Small"))
    return story


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 6.5)
    canvas.drawString(0.6 * inch, 0.35 * inch, f"Engineering analysis report | metrics source: stored validation summary sha256 "
                      f"{m2.summary_sha256()[:20]}... | generated data, not externally validated")
    canvas.drawRightString(letter[0] - 0.6 * inch, 0.35 * inch, f"page {doc.page}")
    canvas.restoreState()


def main(out=OUT_PDF):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out), pagesize=letter, topMargin=0.6 * inch, bottomMargin=0.65 * inch,
                            leftMargin=0.6 * inch, rightMargin=0.6 * inch,
                            title="Material Selection Report - grouped validation")
    doc.build(build_story(), onFirstPage=_footer, onLaterPages=_footer)
    print("Report generated:", out)
    return Path(out)


if __name__ == "__main__":
    main()
