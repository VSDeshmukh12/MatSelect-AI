"""
Wording and helper functions for how prediction reliability is presented in the dashboard.

Pure functions and constants (no Streamlit, no file or model access, nothing is retrained or modified), so the
wording is unit-tested in tests/test_prediction_reliability.py.

Rules implemented here (evidence: grade-wise / leave-one-grade-out validation on the generated dataset):
  * Row-wise random-split scores are NOT performance claims (every held-out grade also appears in training). They may
    only be shown inside a clearly labelled technical section.
  * Thermal-conductivity predictions are experimental and not decision-grade: they are kept out of the main
    prediction table and shown separately with an explicit flag. The saved models are unchanged.
  * No model is presented as a statistically established best model for any property; the limited number of grades
    and the sensitivity of the scores to the random grade-to-fold assignment are disclosed.
  * Hardness is shown with a caution: the three ceramic grades use much larger hardness values (mixed scales) and
    dominate the hardness error.
  * User-facing disclosure word is "generated" (the dashboard never says "synthetic"): the data are generated,
    reference-informed records and there is no external or experimental validation. Technical documentation and the
    PDFs keep the full simulated/generated-data disclosure.
  * Run counts, ranges and standard deviations are derived only from the stored runs of the SAME model and the SAME
    evaluation protocol (never pooled across protocols). A single run has no range and no standard deviation: it is
    shown as "N/A - single run" (with an en dash) and gets no chart error bar. Nothing is recomputed or retrained.
"""
import re

import pandas as pd

THERMAL = "Thermal_Conductivity_W_mK"
HARDNESS = "Hardness_HB"
EXPERIMENTAL_TARGETS = (THERMAL,)
CAUTION_TARGETS = (HARDNESS,)
N_GRADES = 24

# ----------------------------------------------------------------------------- provenance
PROVENANCE_NOTICE = (
    "This prototype was built and evaluated on a reference-informed generated dataset (1000 records, "
    "24 material grades). There is no external or experimental validation. Accuracy on unseen grades is weak to "
    "modest, and thermal-conductivity predictions are experimental and not suitable for decisions."
)

# ----------------------------------------------------------------------------- prediction output
DEFAULT_MODEL_LABEL = "Per-property default model (grade-wise validation)"
STATUS_COLUMN = "Status"
NOTE_COLUMN = "Note"
EXPERIMENTAL_STATUS = "EXPERIMENTAL - unreliable, not decision-grade"
HARDNESS_SHORT_NOTE = "Use with caution - mixed ceramic hardness scales"
THERMAL_SHORT_NOTE = "Experimental - unreliable"
HARDNESS_NOTE = ("Use with caution: ceramic hardness values (about 1,000-2,800) are on a different scale from the "
                 "other grades, and these three grades dominate the hardness error.")
EXPERIMENTAL_POINTER = ("Thermal conductivity is not shown in the table above: it is experimental and not "
                        "decision-grade. It is available in the collapsed section below for reference only.")
EXPERIMENTAL_EXPANDER_LABEL = "Experimental: thermal-conductivity estimate (unreliable - do not use for decisions)"
EXPERIMENTAL_WARNING = (
    "Thermal conductivity is the weakest property: on unseen grades the models explain only about 5-30 % of the "
    "variation (R2 roughly 0.05-0.28 depending on model and protocol, with very wide confidence intervals), typical "
    "errors are about 60-70 % for the tree models, and some models score below simply predicting the training mean. "
    "Values below can be off by large factors, and intervals can include negative values. Do not use them as design "
    "values or in rankings."
)
PREDICTION_WARNING = (
    "Predictions are NOT validated for unseen materials: grade-wise validation on this generated dataset gives "
    "weak-to-modest accuracy, and there is no external or experimental validation. Do not use these values as design "
    "values. Thermal-conductivity estimates are experimental and unreliable; hardness values need caution (mixed "
    "ceramic hardness scales). Row-wise random-split scores are not shown as performance because they reflect "
    "leakage of grades between training and test rows."
)

# ----------------------------------------------------------------------------- model performance / selection
GRADEWISE_DISCLOSURE = (
    "Scores shown here come from grade-wise validation: whole material grades are held out, so each score estimates "
    "accuracy on a grade the model has not seen. Only 24 grades (6 categories) are available, so scores are "
    "high-variance and depend on which grades are held out together (the same model can change by 0.1-0.3 in R2 "
    "between random grade-to-fold assignments, as the stored runs show). Differences between models are mostly within this uncertainty."
)
NO_BEST_MODEL_NOTE = (
    "No model is established as statistically best for any property. The per-property default is only the model "
    "with the highest grade-wise score; the margin over the runner-up is usually within seed and grade uncertainty "
    "(see the win probability and the run-to-run range). Treat the models as comparable."
)
DEFAULT_COLUMN_6FOLD = "Default (grade-wise 6-fold)"
DEFAULT_COLUMN_LOGO = "Default (grade-wise leave-one-grade-out)"
GENERATED_DATA_SENTENCE = "Generated, reference-informed data; no external or experimental validation."
GENERATED_METRICS_WARNING = ("All metrics below are computed on generated data. None of them is external or "
                             "experimental validation.")
GENERATED_RANGE_SUFFIX = "(dataset grades; generated data)"
NA_SINGLE_RUN = "N/A \u2013 single run"   # en dash; shown for range and SD whenever a protocol has one stored run

ROWWISE_EXPANDER_LABEL = ("Technical documentation: row-wise random-split evaluation "
                          "(contains grade leakage - not a performance claim)")
ROWWISE_NOTE = (
    "Row-wise random splitting causes grade leakage: rows of the same grade are in both training and test data (all "
    "24 grades appear in both), and the nine input features identify the grade almost perfectly, so these scores "
    "measure how well a grade is recognised, not how well a new material is predicted. They are retained only as technical documentation and "
    "must not be quoted as accuracy."
)
ROWWISE_COVERAGE_COLUMN = "Row-wise random 6-fold coverage (grade leakage)"
GRADEWISE_FIGURE_CAPTION = ("R2 on unseen grades (bars: mean over each protocol's stored runs; error bars: +-SD across those "
                            "runs, none for single-run protocols), original-configuration models, generated data. Thermal conductivity is "
                            "experimental. R2 <= 0 means no better than predicting the training mean.")
PDF_CURRENT_CAPTION = ("Grade-wise and leave-category-out results, intervals and limitations. Generated data; no external or "
                       "experimental validation. Row-wise random-split results are not included.")
PDF_CURRENT_BUTTON = "Download Engineering PDF Report (grouped validation, tuning, intervals) - current"
INTERVAL_FIGURE_CAPTION = "Measured coverage of the 90% intervals on held-out groups (generated data; no external validation)."
# Clean assets shown by the dashboard (all new files under outputs/phase2a/; the earlier assets are left untouched).
CLEAN_PDF_PARTS = ("outputs", "phase2a", "Material_Selection_Report_Grouped_Validation.pdf")   # path parts, not text
CLEAN_INTERVAL_FIGURE_PARTS = ("outputs", "phase2a", "fig_interval_coverage.png")
# Assets that must NOT be offered/displayed by the dashboard (row-wise results and/or prohibited terminology in them).
WITHHELD_FIGURE_NAMES = ("fig_v2_r2_by_protocol.png", "fig_v2_interval_coverage.png")
WITHHELD_PDF_NAMES = ("Material_Selection_Report_v2_GroupedValidation.pdf", "Material_Selection_Report_Phase2.pdf")

SELECTION_HEADING = "Default model per property (grade-wise validation)"
SELECTION_CAPTION = (
    "The default for each property is chosen with the grade-wise metrics only (R2 0.5 / MAE 0.25 / RMSE 0.25, min-max "
    "normalised across models). It picks the least-bad model, not a good one. " + NO_BEST_MODEL_NOTE
)
UNCERTAINTY_TAB_CAPTION = (
    "The default model per property is the one with the highest score on GRADE-WISE validation (R2/MAE/RMSE on "
    "held-out grades); row-wise random-split metrics are not used. Differences between models are mostly within "
    "seed and grade uncertainty."
)
UNCERTAINTY_TAB_TABLE_CAPTION = ("Generated data. The default is the least-bad model, not a good one, and no model is "
                                 "statistically established as best. Thermal conductivity is experimental and unreliable.")
LIMITATIONS_MD = (
    "- Generated, reference-informed data; no external or experimental validation.\n"
    "- Only 24 grades in 6 categories: grade-wise scores are high-variance (see the bootstrap CIs and the run-to-run range); "
    "~42 rows per grade are not independent samples.\n"
    "- No model is established as best for any property; differences are mostly within seed and grade uncertainty.\n"
    "- Thermal conductivity is experimental and unreliable. Hardness needs caution (mixed ceramic hardness scales).\n"
    "- Held-out grades still resemble training grades (same generator, category siblings in training). "
    "Leave-category-out is reported and is much worse: the models do not extrapolate to new material classes.\n"
    "- Hyper-parameter tuning is reported (nested, grouped CV, small grids); gains over the original settings are "
    "small or within uncertainty for most properties - see the headline table.\n"
    "- Conformal intervals average ~90% over grades but cover individual grades unevenly; they are not valid for new "
    "categories.\n"
    "- Row-wise random-split results (original figures 4-6 and the original PDF) contain grade leakage and are "
    "retained only as technical documentation. The improved models are stored separately from the original saved models."
)

PROTOCOL_EXPLANATION = (
    "**Row-wise random split (technical documentation only)** - one random 80/20 row split. All 24 grades appear in "
    "both train and test (200/200 test rows share a grade with training), so scores reflect interpolation between "
    "rows of grades the model has already seen. It contains grade leakage and is NOT a performance claim; it is "
    "retained only as the historical baseline.\n\n"
    "**Grade-wise validation** - whole grades (grouped by `Material_Name`) are held out; encoders, scaler and models "
    "are fit on training grades only. This is the relevant estimate for predicting a grade the model has not seen. "
    "The 6-fold figures are the mean over repeated random grade-to-fold assignments (6 folds x 4 held-out grades), "
    "computed on pooled out-of-fold predictions; the number of stored runs is shown per model and protocol in the "
    "tables, and leave-one-grade-out is a single run (no range or standard deviation).\n\n"
    "**All protocols use generated, reference-informed data.** None is external or experimental "
    "validation, and none shows how accurate the models would be on measured material properties."
)

# Text that must never reach the dashboard (internal development vocabulary).
FORBIDDEN_UI_TERMS = ("phase 2a", "phase2a", "phase 1b", "scratch", "checkpoint", "baseline audit", "day 7", "day7",
                      "synthetic", "models_v2", "v2_validation", "validation_summary.json", "_tuned", "scaledy",
                      "bundle")


def is_experimental(target):
    return target in EXPERIMENTAL_TARGETS


def property_note(target):
    """Short per-property note for tables: thermal conductivity is experimental, hardness needs caution."""
    if target in EXPERIMENTAL_TARGETS:
        return THERMAL_SHORT_NOTE
    if target in CAUTION_TARGETS:
        return HARDNESS_SHORT_NOTE
    return ""


def split_main_and_experimental(result, prop_col="Property"):
    """Split a prediction-result table into (main, experimental). Experimental rows get an explicit status flag and
    a plain-language note; main rows get a Note column (hardness caution). The input is not modified."""
    mask = result[prop_col].isin(EXPERIMENTAL_TARGETS)
    main = result.loc[~mask].copy().reset_index(drop=True)
    exp = result.loc[mask].copy().reset_index(drop=True)
    main[NOTE_COLUMN] = [property_note(p) for p in main[prop_col]]
    if len(exp):
        exp[STATUS_COLUMN] = EXPERIMENTAL_STATUS
    return main, exp


# ----------------------------------------------------------------------------- stored runs (counts / range / SD)
RUN_KEYS = ("per_seed_pooled", "per_repeat_pooled")   # validation_summary.json / grouped_validation_metrics.json


def stored_runs(block):
    """Per-run pooled metrics stored for ONE model under ONE protocol: a list of {target: {R2, MAE, RMSE}}.
    `block` is that model's own stored entry (it holds both its seeds and its per-run values). The number of stored
    runs must equal the number of stored seeds, otherwise ValueError (nothing is guessed)."""
    for key in RUN_KEYS:
        if key in block:
            runs = block[key]
            break
    else:
        raise ValueError("no stored per-run metrics in this block")
    seeds = block.get("seeds")
    if seeds is not None and len(seeds) != len(runs):
        raise ValueError(f"stored seeds ({len(seeds)}) and stored runs ({len(runs)}) disagree")
    return list(runs)


def n_runs(runs):
    return len(runs)


def run_values(runs, target, metric="R2"):
    return [float(r[target][metric]) for r in runs]


def run_range(runs, target, metric="R2"):
    """(min, max) over the stored runs, or None for a single run (a one-point 'range' is not a range)."""
    if len(runs) < 2:
        return None
    v = run_values(runs, target, metric)
    return min(v), max(v)


def run_sd(runs, target, metric="R2"):
    """Population SD (ddof=0, the same convention as the stored summaries) over the stored runs, or None for a
    single run. A single run has no spread: it is never reported as 0."""
    if len(runs) < 2:
        return None
    v = run_values(runs, target, metric)
    m = sum(v) / len(v)
    return (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5


def run_range_text(runs, target, metric="R2"):
    r = run_range(runs, target, metric)
    return NA_SINGLE_RUN if r is None else f"{r[0]:.2f} to {r[1]:.2f}"


def run_sd_text(runs, target, metric="R2"):
    sd = run_sd(runs, target, metric)
    return NA_SINGLE_RUN if sd is None else f"{sd:.3f}"


def user_facing_text(text):
    """Display-time clean-up of explanatory text that comes from other modules (their wording is not changed): the
    standard disclosure word is "generated", and references to internal file paths are dropped."""
    if not isinstance(text, str):
        return text
    text = re.sub(r"\s*\(see [^()]*\.json\)", "", text)
    text = re.sub(r"\bSynthetic\b", "Generated", text)
    return re.sub(r"\bsynthetic\b", "generated", text)


# ----------------------------------------------------------------------------- user-facing model names
MODEL_DISPLAY = {
    "RandomForest": "Random Forest", "GradientBoosting": "Gradient Boosting", "ExtraTrees": "Extra Trees",
    "ANN_MLP": "Neural network (MLP)", "Ridge": "Ridge regression", "MeanBaseline": "Training-mean baseline",
    "mean_baseline": "Training-mean baseline",
    "ANN_MLP_scaledY": "Neural network (MLP, scaled targets)",
}


def display_model_name(name):
    """Internal model/bundle key -> user-facing label. Unknown names (e.g. the default-model option) pass through.
    The internal key is never changed; this is applied only where text is displayed."""
    if not isinstance(name, str):
        return name
    if name in MODEL_DISPLAY:
        return MODEL_DISPLAY[name]
    if name.endswith("_tuned") and name[:-6] in MODEL_DISPLAY:
        return MODEL_DISPLAY[name[:-6]] + ", tuned"
    return name


def all_user_facing_strings():
    """Every constant string above (used by tests that check the wording rules)."""
    return [v for k, v in globals().items() if k.isupper() and isinstance(v, str)]


def violations(text):
    """Return rule violations found in `text` (empty list = clean)."""
    low = text.lower()
    bad = [t for t in FORBIDDEN_UI_TERMS if t in low]
    if re.search(r"\bv2\b", low):
        bad.append("v2")
    return bad
