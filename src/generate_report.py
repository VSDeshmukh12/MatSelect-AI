"""
Engineering PDF report.

PHASE 2 REVISION: the report now presents BOTH validation protocols (original random row-wise split and
grade-wise validation), the leakage audit, weak-result flags, EMSI selection under grade-wise metrics,
uncertainty-band coverage, and limitations. The previous conclusion ("R2 > 0.92 ... high accuracy ...
validates the feasibility") was based only on the leakage-prone random split and has been removed.

The ORIGINAL PDF (outputs/Material_Selection_Report.pdf) is NOT overwritten; this script writes
outputs/Material_Selection_Report_Phase2.pdf.

Run from project root:  python src/generate_report.py
"""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

try:
    from recommend import recommend_materials
    import metrics_protocols as mp
    import model_selection as ms
except ImportError:  # pragma: no cover - fallback when imported as `src.generate_report`
    from src.recommend import recommend_materials
    from src import metrics_protocols as mp
    from src import model_selection as ms

OUT_PDF = "outputs/Material_Selection_Report_Phase2.pdf"
GV = Path("outputs/grouped_validation")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="H1c", parent=styles["Heading1"], spaceAfter=10))
styles.add(ParagraphStyle(name="H2c", parent=styles["Heading2"], spaceAfter=6, textColor=colors.HexColor("#2c4b6e")))
styles.add(ParagraphStyle(name="Bodyc", parent=styles["BodyText"], spaceAfter=8, leading=14))
styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=7.5, leading=9.5))
styles.add(ParagraphStyle(name="Cell", parent=styles["BodyText"], fontSize=7.5, leading=9))
styles.add(ParagraphStyle(name="Warn", parent=styles["BodyText"], spaceAfter=8, leading=14,
                          backColor=colors.HexColor("#fff3cd"), borderColor=colors.HexColor("#e0a800"),
                          borderWidth=0.8, borderPadding=5))

NICE = {t: t.replace("_", " ") for t in mp.TARGETS}
FLAG_COLORS = {"NO SKILL": "#f5c6cb", "VERY WEAK": "#f8d7da", "WEAK": "#fff3cd", "MODEST": "#e2f0d9"}


def P(text, style="Bodyc"):
    return Paragraph(text, styles[style])


def table(data, col_widths, header_color="#2c4b6e", extra=None):
    hdr = ParagraphStyle("hdr", parent=styles["Cell"], textColor=colors.white, fontName="Helvetica-Bold")
    data = [[Paragraph(str(c), hdr if ri == 0 else styles["Cell"]) if isinstance(c, str) else c for c in row]
            for ri, row in enumerate(data)]
    t = Table(data, colWidths=col_widths, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
          ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 7.5),
          ("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white])]
    t.setStyle(TableStyle(st + (extra or [])))
    return t


def pm(g, key, d):
    return f"{g[key]:.{d}f} ± {g[key + '_std']:.{d}f}"


def metric_table(metric, d):
    orig, g6, lo = mp.load_original(), mp.load_grouped(mp.PROTOCOL_GROUPED), mp.load_grouped(mp.PROTOCOL_LOGO)
    base = mp.load_baseline()
    head = ["Property", "Model", "Original random split", "Grade-wise 6-fold (mean ± SD)", "Grade-wise LOGO",
            "Training-mean baseline*"]
    if metric == "R2":
        head.append("Grade-wise reliability")
    rows, extra = [head], []
    for t in mp.TARGETS:
        for i, m in enumerate(mp.MODELS):
            r = [NICE[t] if i == 0 else "", m, f"{orig[m][t][metric]:.{d}f}", pm(g6[m][t], metric, d),
                 f"{lo[m][t][metric]:.{d}f}", f"{base[t][metric]:.{d}f}" if i == 0 else ""]
            if metric == "R2":
                lab = mp.reliability_label(g6[m][t]["R2"])
                r.append(lab)
                extra.append(("BACKGROUND", (6, len(rows)), (6, len(rows)), colors.HexColor(FLAG_COLORS[lab])))
                if g6[m][t]["R2"] <= 0:
                    extra.append(("TEXTCOLOR", (3, len(rows)), (3, len(rows)), colors.HexColor("#a30000")))
            rows.append(r)
    widths = [1.15, 1.05, 0.95, 1.25, 0.8, 0.8] + ([0.9] if metric == "R2" else [])
    return table(rows, [w * inch * (0.93 if metric == "R2" else 1.08) for w in widths], extra=extra)


def build_story():
    story = []
    audit = json.load(open(GV / "original_split_audit.json"))
    ident = json.load(open(GV / "grade_identifiability.json"))
    df = pd.read_csv("data/materials_dataset.csv")
    grp = mp.load_grouped(mp.PROTOCOL_GROUPED)
    sel = ms.selection_report("grouped")
    sel_hist = ms.selection_report("random_split_historical")
    sel_logo = ms.selection_report("grouped_logo")

    # ---------- Title ----------
    story.append(P("AI-Based Intelligent Material Selection and Mechanical Property Prediction System", "H1c"))
    story.append(P("Engineering Analysis Report - Phase 2 revision (grade-wise validation integrated)", "Heading2"))
    story.append(Spacer(1, 6))
    story.append(P("<b>Read first.</b> All figures in this report come from a <b>synthetic, reference-informed dataset</b> "
                   "(1000 generated records, 24 material grades). Neither validation protocol below is external or "
                   "real-world validation; the results do <b>not</b> establish how accurately these models would predict "
                   "measured properties of real materials. The original random-split scores are shown only as a "
                   "historical baseline and are not evidence of performance on unseen grades.", "Warn"))
    story.append(P(f"Dataset: {len(df)} records, {df['Material_Category'].nunique()} categories, "
                   f"{df['Material_Name'].nunique()} distinct material grades; properties include tensile strength, "
                   "yield strength, hardness, fatigue strength, thermal conductivity, cost and sustainability score."))
    story.append(Image("outputs/plot_category_distribution.png", width=4.2 * inch, height=2.8 * inch))
    story.append(Image("outputs/plot_tensile_vs_density.png", width=4.2 * inch, height=3.15 * inch))
    story.append(PageBreak())

    # ---------- 1. Validation protocols & leakage audit ----------
    story.append(P("1. Validation Protocols and Leakage Audit", "H2c"))
    story.append(P("Three regression models (Random Forest, Gradient Boosting, MLP neural network) predict five properties "
                   "from nine design-level features (category, density, melting point, service temperature, cost, "
                   "corrosion resistance, machinability, sustainability, recyclability)."))
    story.append(P("<b>Original protocol (historical baseline).</b> One random row-wise 80/20 split "
                   f"({audit['n_train']} train / {audit['n_test']} test). <b>Audit finding:</b> "
                   f"{audit['grades_in_both_train_and_test']} of {audit['n_grades']} grades appear in both train and test, and "
                   f"{audit['test_rows_whose_grade_is_in_train']} of {audit['n_test']} test rows "
                   f"({audit['test_rows_whose_grade_is_in_train_pct']:.0f}%) belong to a grade also present in training. "
                   "A classifier trained on the same training rows identifies the grade of the test rows from the nine "
                   f"input features with {ident['grade_identification_accuracy_from_9_features_on_original_test_rows']*100:.0f}% "
                   f"accuracy (chance {ident['chance_level']*100:.1f}%). The row-wise split therefore measures "
                   "interpolation between rows of grades already seen. Additionally, the original label encoders were fit on "
                   "the full dataset before splitting (minor); the scaler and models were fit on training rows only. "
                   "The saved models reproduce the reported metrics exactly "
                   f"(max difference {audit['saved_models_recompute_vs_reported_max_abs_diff']})."))
    story.append(P("<b>Grade-wise protocol (used for any claim about unseen grades).</b> Whole grades "
                   "(grouped by <i>Material_Name</i>) are held out. Encoders, scaler and models are fit on training grades only; "
                   "held-out grades are only transformed/predicted. Primary results: 6 folds x 4 held-out grades, "
                   "5 random grade-to-fold assignments, metrics computed on pooled out-of-fold predictions and reported "
                   "as mean ± SD over repeats. Leave-one-grade-out (24 folds) is shown as a second view. Same hyper-parameters "
                   "as the original models; no tuning was performed. Leakage unit tests (no grade overlap, train-only fits, "
                   "invariance to corrupted held-out rows) pass."))
    story.append(P("<b>Which numbers to use:</b> only the grade-wise columns describe behaviour on grades the model has not "
                   "seen - and even those are synthetic-data estimates. 'Original random split' columns are retained for "
                   "transparency and historical comparison.", "Small"))
    story.append(PageBreak())

    # ---------- 2. Performance comparison ----------
    story.append(P("2. Performance Comparison: Original Random Split vs Grade-wise Validation", "H2c"))
    story.append(P("Table 2a - R<super>2</super>. Negative values are shown unmodified: R<super>2</super> &lt; 0 means worse than predicting the training mean. "
                   "*Baseline = predicting the training-fold mean, grade-wise 6-fold.", "Small"))
    story.append(metric_table("R2", 3))
    story.append(Spacer(1, 6))
    story.append(P("Reliability labels are descriptive conventions on the grade-wise 6-fold R<super>2</super> "
                   f"({mp.WEAK_R2_TIERS}); they are not statistical tests.", "Small"))
    story.append(Spacer(1, 6))
    story.append(Image(str(GV / "plot_r2_protocol_comparison.png"), width=6.8 * inch, height=2.85 * inch))
    story.append(PageBreak())
    story.append(P("Table 2b - MAE (same units as each property: MPa, HB, W/m·K).", "Small"))
    story.append(metric_table("MAE", 2))
    story.append(Spacer(1, 10))
    story.append(P("Table 2c - RMSE.", "Small"))
    story.append(metric_table("RMSE", 2))
    story.append(Spacer(1, 6))
    story.append(P("Original-protocol numbers come from a single 80/20 split (200 test rows); grade-wise numbers pool all 1000 "
                   "rows out-of-fold. A like-for-like random 6-fold run with the same code (Phase 1 report) gives "
                   "mean R<super>2</super> 0.949-0.957, so the drop is attributable to holding out whole grades, not to the change of harness.",
                   "Small"))
    story.append(PageBreak())

    # ---------- 3. Weak results ----------
    story.append(P("3. Weak and Negative Results (flagged)", "H2c"))
    weak = mp.weak_results(mp.PROTOCOL_GROUPED, 0.25)
    t_rf = grp["RandomForest"]["Thermal_Conductivity_W_mK"]
    t_gb = grp["GradientBoosting"]["Thermal_Conductivity_W_mK"]
    t_nn = grp["ANN_MLP"]["Thermal_Conductivity_W_mK"]
    lo = mp.load_grouped(mp.PROTOCOL_LOGO)
    story.append(P("<b>Thermal conductivity is the weakest target.</b> Under grade-wise 6-fold validation R<super>2</super> is "
                   f"{t_rf['R2']:.3f} (Random Forest), {t_gb['R2']:.3f} (Gradient Boosting) and "
                   f"{t_nn['R2']:.3f} (MLP) versus 0.99+ under the original split. The MLP is <b>worse than predicting the "
                   f"training mean</b> (negative R<super>2</super>), and the two tree models are barely better "
                   f"(SD over repeats {t_rf['R2_std']:.2f} and {t_gb['R2_std']:.2f}, comparable to the R<super>2</super> values themselves). "
                   f"Mean absolute error for the tree models is about {t_rf['MAE']:.0f}-{t_gb['MAE']:.0f} W/m·K, against "
                   f"{mp.load_baseline()['Thermal_Conductivity_W_mK']['MAE']:.0f} W/m·K for the training-mean baseline. "
                   "Leave-one-grade-out R<super>2</super> for Random Forest is "
                   f"{lo['RandomForest']['Thermal_Conductivity_W_mK']['R2']:.2f} - still weak. Thermal-conductivity "
                   "predictions from these models should not be used for engineering decisions.", "Warn"))
    story.append(P("Other flagged results (grade-wise 6-fold R<super>2</super> &lt; 0.25 or negative):"))
    for m, t, r2, lab in weak:
        story.append(P(f"&bull; {NICE[t]} - {m}: R<super>2</super> = {r2:.3f} ({lab})", "Small"))
    story.append(Spacer(1, 4))
    story.append(P("Tensile, yield and fatigue strength reach only R<super>2</super> "
                   f"{min(grp[m][t]['R2'] for m in mp.MODELS for t in mp.TARGETS[:2] + [mp.TARGETS[3]]):.2f}-"
                   f"{max(grp[m][t]['R2'] for m in mp.MODELS for t in mp.TARGETS[:2] + [mp.TARGETS[3]]):.2f} on unseen grades "
                   "(weak to modest); hardness is the strongest at "
                   f"{min(grp[m]['Hardness_HB']['R2'] for m in mp.MODELS):.2f}-{max(grp[m]['Hardness_HB']['R2'] for m in mp.MODELS):.2f}. "
                   "Errors are largest for grades that are unlike their training neighbours (e.g. PTFE, ceramics, GFRP; per-grade "
                   "table in outputs/grouped_validation/per_grade_LOGO_errors.csv)."))

    # ---------- 4. EMSI ----------
    story.append(P("4. Model Selection (EMSI) Under Grade-wise Metrics", "H2c"))
    story.append(P("EMSI scores each model per property from min-max-normalised R<super>2</super> (0.5), MAE (0.25) and RMSE (0.25); the "
                   "formula is unchanged. Selection intended to generalise to unseen grades now uses the grade-wise 6-fold "
                   "metrics (default); the original random-split selection is kept for comparison only. It is a deterministic "
                   "function of the metric JSON (python src/model_selection.py reproduces the table)."))
    rows = [["Property", "Selected (grade-wise 6-fold)", "Winner R<super>2</super>", "Flags", "Selected (grade-wise LOGO)",
             "Selected (original random split, historical)"]]
    extra = []
    for t in mp.TARGETS:
        e, el, eh = sel["properties"][t], sel_logo["properties"][t], sel_hist["properties"][t]
        flags = [e["reliability_label"]] + (["TIE within 1 SD"] if e.get("tie_within_1SD") else [])
        lab = e["reliability_label"]
        extra.append(("BACKGROUND", (3, len(rows)), (3, len(rows)), colors.HexColor(FLAG_COLORS[lab])))
        rows.append([NICE[t], e["selected_model"], f"{e['winner_R2']:.3f}", ", ".join(flags),
                     el["selected_model"], eh["selected_model"]])
    story.append(table(rows, [1.5 * inch, 1.2 * inch, 0.7 * inch, 1.5 * inch, 1.1 * inch, 1.3 * inch], extra=extra))
    story.append(Spacer(1, 4))
    story.append(P(f"Best single model by mean R<super>2</super> across properties: grade-wise 6-fold = <b>{sel['best_single_model_by_mean_R2']}</b> "
                   f"(historical random split picked {sel_hist['best_single_model_by_mean_R2']}). Selection is not stable across "
                   "protocols or grades: the 6-fold and leave-one-grade-out variants disagree for some properties, and for "
                   "hardness and thermal conductivity the winner's lead is within one SD across repeats. EMSI picks the "
                   "least-bad model, not a good one; min-max normalisation over only three models also exaggerates small "
                   "differences. The saved models are the original artifacts (fit on the random 80% split); grade-wise metrics "
                   "describe the same algorithms and hyper-parameters re-fit on training grades only.", "Small"))
    story.append(PageBreak())

    # ---------- 5. Uncertainty ----------
    story.append(P("5. Prediction Intervals (uncertainty) - Correction and Measured Coverage", "H2c"))
    story.append(P("The prediction band is the raw 5th-95th percentile spread across Random Forest trees. <b>It is not calibrated.</b> "
                   "An earlier description said the band was width-adjusted using held-out RMSE; in fact the adjustment multiplier "
                   "has always been fixed at 1.0, so no calibration is applied (the module's 'calibrated' flag is now always False). "
                   "No conformal method or coverage guarantee is implemented."))
    cov_file = GV / "uncertainty_coverage.json"
    if cov_file.exists():
        cov = json.load(open(cov_file))
        rows = [["Property", "Random 6-fold coverage", "Grade-wise 6-fold coverage", "Nominal"]]
        for t in mp.TARGETS:
            rows.append([NICE[t], f"{cov['random_6fold'][t]['coverage_mean']:.2f}",
                         f"{cov['grouped_6fold'][t]['coverage_mean']:.2f}", f"{cov['nominal_coverage']:.2f}"])
        story.append(table(rows, [2 * inch, 1.6 * inch, 1.8 * inch, 0.8 * inch]))
        g = [cov["grouped_6fold"][t]["coverage_mean"] for t in mp.TARGETS]
        story.append(Spacer(1, 4))
        story.append(P(f"Measured out-of-fold (Random Forest, {len(cov['seeds'])} repeats): coverage of true values by the band is "
                       f"{min(g):.2f}-{max(g):.2f} under grade-wise validation against a nominal {cov['nominal_coverage']:.2f}. "
                       + ("The band is <b>over-confident</b> for unseen grades: it should be read as a relative indicator of tree "
                          "disagreement, not as a probability interval. " if max(g) < cov['nominal_coverage'] else
                          "Coverage is not uniformly below nominal, but it is uncontrolled and varies by property. ")
                       + "It reflects model variance only, and the data are synthetic.", "Small"))
        p = GV / "plot_uncertainty_coverage.png"
        if p.exists():
            story.append(Image(str(p), width=5.2 * inch, height=2.9 * inch))
    else:
        story.append(P("Coverage measurement file not found; run src/uncertainty_coverage.py.", "Small"))
    story.append(P("The risk-aware ranking variant (dashboard) substitutes these uncalibrated lower bounds for tensile and yield "
                   "strength; it is an advisory heuristic, not a calibrated risk assessment.", "Small"))
    story.append(PageBreak())

    # ---------- 6. Recommendation example ----------
    story.append(P("6. Intelligent Material Recommendation - Example Query", "H2c"))
    story.append(P("Use case: lightweight, high-strength structural component with cost sensitivity (min tensile 300 MPa, "
                   "min yield 200 MPa, density under 5.0 g/cm3, cost under $15/kg). The ranking engines (weighted score and "
                   "AHP-TOPSIS) use property values stored in the dataset, <b>not</b> ML predictions, so their ranking does not "
                   "depend on the prediction-model accuracy reported above (only the advisory risk-aware variant does). "
                   "The dataset values are themselves synthetic, so rankings are demonstrations of the method, not material "
                   "recommendations for real design. (The weighted ranking scores individual records, so one grade can occupy "
                   "several rows.)"))
    ranked, err = recommend_materials(min_tensile=300, min_yield=200, max_density=5.0, max_cost=15, top_n=8)
    if err:
        story.append(P(err))
    else:
        rec = [["Material", "Match Score", "Tensile (MPa)", "Density", "Cost ($/kg)", "Sustainability"]]
        for _, r in ranked.iterrows():
            rec.append([r["Material_Name"], f"{r['Match_Score']:.1f}", f"{r['Tensile_Strength_MPa']:.0f}",
                        f"{r['Density_g_cm3']:.2f}", f"{r['Cost_USD_per_kg']:.2f}", f"{r['Sustainability_Score_0to100']:.0f}"])
        story.append(table(rec, [1.8 * inch, 0.9 * inch, 1 * inch, 0.8 * inch, 0.9 * inch, 1.1 * inch], header_color="#5a9367"))
        top = ranked.iloc[0]
        story.append(Spacer(1, 6))
        story.append(P(f"Top-ranked in this example: <b>{top['Material_Name']}</b> (Match Score {top['Match_Score']:.1f}/100)."))

    story.append(Spacer(1, 8))
    story.append(P("Random Forest feature importance (tensile strength). Importance describes what the fitted model relies on; "
                   "it is not a causal or validated physical relationship, and on this data several inputs act as grade identifiers.",
                   "Small"))
    story.append(Image("outputs/plot_feature_importance.png", width=3.8 * inch, height=2.5 * inch))
    story.append(PageBreak())

    # ---------- 7. Conclusion & limitations ----------
    story.append(P("7. Conclusion and Limitations", "H2c"))
    story.append(P("The prototype demonstrates an end-to-end pipeline: property-prediction models, multi-criteria ranking "
                   "(AHP-TOPSIS), explainability, uncertainty indicators and reporting. Under the leakage-prone random split the "
                   "models score R<super>2</super> of about 0.92-1.00, but that figure mostly reflects recognising grades seen in training. "
                   "On held-out grades the models are weak to modest: mean R<super>2</super> across the five properties is "
                   + ", ".join(f"{m} {sum(grp[m][t]['R2'] for t in mp.TARGETS)/5:.2f}" for m in mp.MODELS)
                   + ", with thermal conductivity near zero or negative. The results support the pipeline as a "
                   "<b>prototype</b>; they do <b>not</b> support claims of high predictive accuracy for new materials."))
    for s in [
        "<b>Synthetic data:</b> reference-informed generated records; scores measure learning of the generator's structure, "
        "not accuracy against measured properties. No external or real-world validation was performed.",
        "<b>Only 24 grades:</b> grade-wise scores are high-variance and depend on which grades are held out; the ~42 rows per "
        "grade are not independent samples of reality.",
        "<b>Held-out grades are still similar to training grades</b> (same generator, category siblings remain in training); a "
        "leave-category-out test would be harsher and has not been run.",
        "<b>No hyper-parameter tuning</b> was done, by design (original hyper-parameters reused); these are baselines.",
        "<b>Uncertainty bands</b> are uncalibrated tree spreads with no coverage guarantee (Section 5).",
        "<b>Saved models</b> are the original artifacts; Figures 4-6 of the earlier paper/figure set and the original PDF "
        "are based on the random split and are retained as historical material.",
        "<b>Property predictions</b> from the dashboard are not validated for unseen grades and should not be used as design values.",
    ]:
        story.append(P("&bull; " + s, "Small"))
    return story


def main():
    doc = SimpleDocTemplate(OUT_PDF, pagesize=letter, topMargin=0.6 * inch, bottomMargin=0.6 * inch,
                            title="Material Selection Report - Phase 2 (grade-wise validation)")
    doc.build(build_story())
    print(f"Report generated: {OUT_PDF}")


if __name__ == "__main__":
    main()
