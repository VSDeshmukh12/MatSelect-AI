"""
Phase 2A correction tests: broad Streamlit AppTest coverage of the dashboard and regression tests for provenance
wording, prohibited terminology and stored run counts.

  test_cov_*    every tab renders, every selector/radio is exercised, tables/charts/captions/expanders are present
  test_prov_*   provenance wording ("generated", no external or experimental validation) on every view
  test_term_*   prohibited dashboard terminology (synthetic, v2, internal model/bundle names, development terms)
  test_runs_*   run counts / ranges / SDs shown in the UI equal the stored runs of the same model and protocol;
                single-run protocols show "N/A - single run" and no chart error bar

The dashboard is driven only through widgets that do not write anything ("Submit Feedback", which appends to the
protected feedback log, is never clicked). Run with `python -m pytest tests/test_ui_coverage_phase2a.py` or
`python tests/test_ui_coverage_phase2a.py`.
"""
import base64
import json
import logging
import os
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

import numpy as np
import pandas as pd

import prediction_reliability as rel

EXPECTED_TABS = ["Dataset Explorer", "Property Prediction", "Material Recommendation", "Model Performance",
                 "Advanced AHP-TOPSIS", "Uncertainty & SHAP", "Feedback / Closed-Loop"]
INPUT_KINDS = {"selectbox", "radio", "slider", "number_input", "text_input", "multiselect", "checkbox",
               "select_slider", "toggle", "date_input", "time_input", "text_area", "button", "download_button"}
# terms that must never appear anywhere in visible dashboard text (case-insensitive regexes)
PROHIBITED = [r"synthetic", r"\bv2\b", r"v2_", r"_v2", r"models_v2", r"validation_summary\.json", r"_tuned", r"scaledy",
              r"\bbundles?\b", r"\.joblib", r"phase ?2a", r"phase ?1b", r"checkpoint", r"scratch", r"day ?7"]
INTERNAL_MODEL_KEYS = {"RandomForest", "GradientBoosting", "ExtraTrees", "Ridge", "ANN_MLP", "ANN_MLP_scaledY",
                       "RandomForest_tuned", "GradientBoosting_tuned", "ExtraTrees_tuned", "Ridge_tuned",
                       "ANN_MLP_scaledY_tuned", "MeanBaseline"}


# =============================================================================== visible-text collector
def collect(at):
    """(kind, text) for all visible text: titles, markdown, captions, alerts, tab/expander labels, widget labels and
    option labels (as displayed), button labels, and every column name / index / string cell of tables."""
    out = []

    def add(kind, s):
        if isinstance(s, str) and s.strip():
            out.append((kind, s))

    def walk(node):
        kind = getattr(node, "type", type(node).__name__)
        if kind in ("tab", "expander"):
            add(kind, getattr(node, "label", None))
        if hasattr(node, "children"):
            for ch in node.children.values():
                walk(ch)
            return
        if kind in ("dataframe", "table"):
            v = getattr(node, "value", None)
            if isinstance(v, pd.DataFrame):
                for c in v.columns:
                    add(kind + "-column", str(c))
                for i in v.index:
                    add(kind + "-index", i if isinstance(i, str) else None)
                for c in v.columns:
                    for x in v[c]:
                        add(kind + "-cell", x)
            return
        if kind in INPUT_KINDS:
            add(kind + "-label", getattr(node, "label", None))
            for o in (getattr(node, "options", None) or []):
                add(kind + "-option", str(o))
            return
        for a in ("value", "label", "body"):
            add(kind, getattr(node, a, None))
        proto = getattr(node, "proto", None)
        if proto is not None:
            add(kind + "-caption", getattr(proto, "caption", None))

    walk(at.main)
    return out


# =============================================================================== scenario driver (runs once)
_SNAP = {}


def _snapshot(name, at):
    frames = []
    for el in list(at.dataframe) + list(at.table):
        if isinstance(el.value, pd.DataFrame):
            frames.append(el.value.copy())
    charts = []
    for el in at.get("plotly_chart"):
        charts.append(json.loads(el.proto.spec))
    _SNAP[name] = {"text": collect(at), "exc": [str(e.value) for e in at.exception], "frames": frames,
                   "charts": charts, "tabs": [t.label for t in at.tabs],
                   "radio": {r.key: list(r.options) for r in at.radio if r.key},
                   "selectbox": {(s.key or s.label): list(s.options) for s in at.selectbox},
                   "buttons": [b.label for b in at.button], "downloads": [d.label for d in at.get("download_button")],
                   "expanders": [e.label for e in at.expander], "infos": [e.value for e in at.info],
                   "warnings": [e.value for e in at.warning], "errors": [e.value for e in at.error],
                   "captions": [e.value for e in at.caption], "markdown": [e.value for e in at.markdown],
                   "subheaders": [e.value for e in at.subheader]}


def _btn(at, label):
    return [b for b in at.button if b.label == label][0]


def _new():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()


def _scenarios():
    if _SNAP:
        return _SNAP
    at = _new(); _snapshot("initial", at)

    # --- Dataset Explorer / Property Prediction inputs
    at.multiselect[0].set_value(["Alloy"]).run(); _snapshot("explorer_filter", at)
    for i in range(len(at.selectbox[0].options)):
        at.selectbox[0].select_index(i).run()
        _snapshot(f"category_{i}", at)
    at.selectbox[0].select_index(0).run()
    _btn(at, "Load this grade's values").click().run(); _snapshot("load_grade", at)
    at.selectbox(key="corr").select_index(0).run(); at.selectbox(key="recy").select_index(1).run()
    at.slider(key="dens").set_value(4.0).run(); _snapshot("inputs_changed", at)

    # --- original model set
    at = _new(); at = _btn(at, "Predict Properties").click().run(); _snapshot("predict_original_default", at)
    sel = [s for s in at.selectbox if s.label == "Model"][0]
    for i in range(1, len(sel.options)):
        [s for s in at.selectbox if s.label == "Model"][0].select_index(i).run()
        at = _btn(at, "Predict Properties").click().run(); _snapshot(f"predict_original_model_{i}", at)

    # --- improved model set (every model option)
    at = _new()
    at.radio(key="model_source").set_value([o for o in at.radio(key="model_source").options if o.startswith("Improved")][0]).run()
    _snapshot("improved_selected", at)
    n = len([s for s in at.selectbox if s.label == "Model"][0].options)
    for i in range(n):
        [s for s in at.selectbox if s.label == "Model"][0].select_index(i).run()
        at = _btn(at, "Predict Properties").click().run(); _snapshot(f"predict_improved_model_{i}", at)

    # --- Model Performance tab: every metric, every protocol, every interval protocol
    at = _new()
    for metric in ("MAE", "RMSE", "R2"):
        at.radio(key="perf_metric").set_value(metric).run(); _snapshot(f"perf_metric_{metric}", at)
    for i, _ in enumerate(at.selectbox(key="v2_protocol").options):
        for metric in ("R2", "MAE", "RMSE"):
            at.selectbox(key="v2_protocol").select_index(i).run()
            at.radio(key="v2_metric").set_value(metric).run(); _snapshot(f"v2_protocol_{i}_{metric}", at)
    for i, _ in enumerate(at.selectbox(key="v2_cov_protocol").options):
        at.selectbox(key="v2_cov_protocol").select_index(i).run(); _snapshot(f"v2_cov_{i}", at)

    # --- recommendation, AHP-TOPSIS, uncertainty/SHAP, feedback (no feedback is written)
    at = _new(); at = _btn(at, "Get Recommendations").click().run(); _snapshot("recommendations", at)
    prof = [s for s in at.selectbox if s.label == "Application Profile"][0]
    for i in range(len(prof.options)):
        [s for s in at.selectbox if s.label == "Application Profile"][0].select_index(i).run()
        at = _btn(at, "Run AHP-TOPSIS Ranking").click().run(); _snapshot(f"ahp_profile_{i}", at)
    for label in ("Run Risk-Aware Ranking (advisory)", "Run Weight Sensitivity Analysis"):
        if any(b.label == label for b in at.button):
            at = _btn(at, label).click().run(); _snapshot("ahp_" + label.split()[1].lower(), at)
    _snapshot("feedback_tab_after_ranking", at)
    at = _btn(at, "Explain Prediction").click().run(); _snapshot("explain_prediction", at)
    [s for s in at.selectbox if s.label == "Material row (by ID)"][0].select_index(5).run()
    at = _btn(at, "Explain Prediction").click().run(); _snapshot("explain_prediction_row6", at)
    return _SNAP


def _all(prefix=""):
    return {k: v for k, v in _scenarios().items() if k.startswith(prefix)}


def _decode(a):
    if isinstance(a, dict) and "bdata" in a:
        return np.frombuffer(base64.b64decode(a["bdata"]), dtype=a["dtype"]).tolist()
    return a


# =============================================================================== coverage
def test_cov_every_scenario_renders_without_exception():
    sc = _scenarios()
    assert len(sc) >= 45
    bad = {k: v["exc"] for k, v in sc.items() if v["exc"]}
    assert not bad, bad


def test_cov_all_seven_tabs_are_present_in_every_view():
    for name, s in _scenarios().items():
        assert s["tabs"] == EXPECTED_TABS, (name, s["tabs"])


def test_cov_selectors_offer_the_expected_options_and_user_facing_model_names():
    s = _scenarios()["initial"]
    assert s["radio"]["perf_metric"] == ["R2", "MAE", "RMSE"] and s["radio"]["v2_metric"] == ["R2", "MAE", "RMSE"]
    assert s["radio"]["model_source"][0].startswith("Original saved models")
    assert s["radio"]["model_source"][1] == "Improved models (tuned with grouped CV, 90% conformal interval)"
    assert s["selectbox"]["v2_protocol"] == ["Grade-wise 6-fold", "Grade-wise LOGO",
                                              "Leave-category-out (no category feature)",
                                              "Leave-category-out (category=unknown)"]
    assert s["selectbox"]["v2_cov_protocol"] == ["Grade-wise 6-fold", "Leave-category-out (no category feature)"]
    assert s["selectbox"]["Application Profile"][0] == "General Engineering" and len(s["selectbox"]["Application Profile"]) == 6
    assert s["selectbox"]["Model"] == ["Random Forest", "Gradient Boosting", "Neural network (MLP)"]
    imp = _scenarios()["improved_selected"]["selectbox"]["Model"]
    assert imp[0] == rel.DEFAULT_MODEL_LABEL and len(imp) == 6
    assert imp[1:] == ["Random Forest, tuned", "Gradient Boosting, tuned", "Extra Trees, tuned", "Ridge regression, tuned",
                       "Neural network (MLP, scaled targets), tuned"]
    for k in ("grade_6fold", "grade_LOGO"):
        assert k not in " ".join(s["selectbox"]["v2_protocol"])                      # raw keys never displayed
    assert not any("random" in o.lower() for o in s["selectbox"]["v2_protocol"])     # no row-wise protocol offered


def test_cov_buttons_downloads_and_expanders_are_present_with_user_facing_labels():
    s = _scenarios()["initial"]
    for b in ("Load this grade's values", "Predict Properties", "Get Recommendations", "Run AHP-TOPSIS Ranking", "Explain Prediction"):
        assert b in s["buttons"], b
    assert rel.PDF_CURRENT_BUTTON in s["downloads"]
    # Asset cleanup: the earlier (row-wise) PDF download and the row-wise figure expander were removed; the
    # final cleanup: the historical original PDF is no longer offered either (file preserved on disk).
    assert "Download earlier PDF report" not in s["downloads"] and "Download ORIGINAL (historical) PDF" not in s["downloads"]
    assert not any("Historical report" in l for l in s["expanders"])
    assert not any("Earlier report" in l or "protocol comparison figure" in l for l in s["expanders"])
    assert any(l.startswith("Technical documentation: row-wise random-split evaluation") for l in s["expanders"])


def test_cov_every_tab_shows_its_main_content():
    s = _scenarios()
    assert any("Model Performance: grade-wise" in x for x in s["initial"]["subheaders"])
    assert any("Advanced Multi-Criteria Recommendation" in x for x in s["initial"]["subheaders"])
    assert any("Prediction Uncertainty & SHAP Explainability" in x for x in s["initial"]["subheaders"])
    assert any("Recommendation Feedback" in x for x in s["initial"]["subheaders"])
    assert len(s["initial"]["charts"]) >= 3 and len(s["initial"]["frames"]) >= 5
    ahp = s["ahp_profile_0"]
    assert any(len(f) >= 3 for f in ahp["frames"]) and not ahp["exc"]
    assert s["ahp_profile_0"]["frames"] != [] and s["recommendations"]["frames"] != []
    assert any("Kernel" in c or "SHAP" in c for c in s["explain_prediction"]["captions"])


def test_cov_explain_prediction_uses_user_facing_interval_wording():
    # the conformal-interval line is shown only when the improved models load; if it is shown it must be user-facing
    for name in ("explain_prediction", "explain_prediction_row6"):
        lines = [t for k, t in _scenarios()[name]["text"] if "conformal 90% interval" in t.lower()]
        for t in lines:
            assert t.startswith("Conformal 90% interval for Tensile Strength (") and "_tuned" not in t and "v2" not in t.lower()


def test_cov_prediction_tables_keep_thermal_out_of_the_main_table_for_every_model():
    for name, s in _all("predict_").items():
        tabs = [f for f in s["frames"] if "Property" in f.columns and "Predicted Value" in f.columns]
        assert len(tabs) == 2, name
        main, exp = tabs
        assert rel.THERMAL not in set(main["Property"]) and len(main) == 4, name
        assert list(exp["Property"]) == [rel.THERMAL] and exp[rel.STATUS_COLUMN].iloc[0] == rel.EXPERIMENTAL_STATUS, name
        assert rel.EXPERIMENTAL_EXPANDER_LABEL in s["expanders"] and rel.EXPERIMENTAL_WARNING in s["warnings"], name
        assert "Hardness_HB" in set(main["Property"]) and "caution" in main[main.Property == "Hardness_HB"][rel.NOTE_COLUMN].iloc[0].lower()


def test_cov_model_name_columns_never_show_internal_keys():
    for name, s in _scenarios().items():
        for f in s["frames"]:
            for c in f.columns:
                if f[c].dtype == object:
                    bad = set(f[c].astype(str)) & INTERNAL_MODEL_KEYS
                    assert not bad, (name, c, bad)
            bad = {str(i) for i in f.index} & INTERNAL_MODEL_KEYS
            assert not bad, (name, bad)


def test_cov_performance_tab_variants_render_expected_columns():
    for metric in ("R2", "MAE", "RMSE"):
        frames = _scenarios()[f"perf_metric_{metric}"]["frames"]
        main = [f for f in frames if f"{metric} (grade-wise 6-fold)" in f.columns][0]
        assert "Grade-wise 6-fold runs" in main.columns and "Grade-wise LOGO runs" in main.columns
        assert ("Grade-wise 6-fold R2 SD across runs" in main.columns) == (metric == "R2")
        assert not any("random" in str(c).lower() for c in main.columns)
    for i in range(4):
        for metric in ("R2", "MAE", "RMSE"):
            f = [x for x in _scenarios()[f"v2_protocol_{i}_{metric}"]["frames"] if "Runs (this protocol)" in x.columns]
            assert len(f) == 1, (i, metric)


# =============================================================================== provenance wording
def _joined(s):
    return "\n".join(t for _, t in s["text"])


def test_prov_banner_and_generated_wording_on_every_view():
    for name, s in _scenarios().items():
        assert rel.PROVENANCE_NOTICE in s["infos"], name
        j = _joined(s).lower()
        assert "generated" in j and "no external or experimental validation" in j, name
        assert "synthetic" not in j, name


def test_prov_standard_word_is_generated_in_all_approved_constants():
    for const in (rel.PROVENANCE_NOTICE, rel.PREDICTION_WARNING, rel.GENERATED_METRICS_WARNING, rel.GENERATED_DATA_SENTENCE,
                  rel.GENERATED_RANGE_SUFFIX, rel.GRADEWISE_FIGURE_CAPTION if hasattr(rel, "GRADEWISE_FIGURE_CAPTION") else "generated",
                  rel.PROTOCOL_EXPLANATION, rel.LIMITATIONS_MD, rel.UNCERTAINTY_TAB_TABLE_CAPTION):
        assert "generated" in const.lower() and "synthetic" not in const.lower(), const[:60]
    for const in (rel.PROVENANCE_NOTICE, rel.GENERATED_DATA_SENTENCE, rel.PROTOCOL_EXPLANATION, rel.LIMITATIONS_MD):
        assert "external or experimental validation" in const.lower(), const[:60]


def test_prov_performance_tab_discloses_generated_data_and_no_external_validation():
    s = _scenarios()["initial"]
    assert rel.GENERATED_METRICS_WARNING in s["warnings"]
    assert rel.GRADEWISE_DISCLOSURE in s["infos"] and rel.LIMITATIONS_MD in s["markdown"]
    assert any(rel.GENERATED_DATA_SENTENCE in c for c in s["captions"])                 # improved-model validation caption
    assert any(rel.GENERATED_RANGE_SUFFIX in t for _, t in s["text"]) or "Inputs lie inside" not in _joined(s)


def test_prov_prediction_views_disclose_unvalidated_unseen_materials():
    for name, s in _all("predict_").items():
        assert any("NOT validated for unseen materials" in w and "generated" in w.lower() for w in s["warnings"]), name


def test_prov_pdf_documentation_keeps_its_technical_disclosure_unchanged():
    # technical documentation keeps the full generated/simulated-data disclosure; the PDFs are protected and untouched
    import subprocess
    pdf = ROOT / "outputs" / "Material_Selection_Report_Phase2.pdf"
    txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True).stdout
    if not txt.strip():
        return
    flat = " ".join(txt.split()).lower()
    assert "generated records" in flat and "external or real-world validation" in flat


# =============================================================================== prohibited terminology
def test_term_no_prohibited_term_in_any_visible_text_in_any_view():
    for name, s in _scenarios().items():
        for kind, t in s["text"]:
            for pat in PROHIBITED:
                assert not re.search(pat, t, re.I), (name, kind, pat, t[:120])


def test_term_prohibited_term_scan_actually_detects_violations():
    probes = ["Improved v2 models", "RandomForest_tuned", "Synthetic data", "outputs/v2_validation/validation_summary.json",
              "ANN_MLP_scaledY", "model bundle", "Phase 2A scratch copy"]
    for p in probes:
        assert any(re.search(pat, p, re.I) for pat in PROHIBITED), p
    for ok in ("Improved models (tuned with grouped CV)", "Generated, reference-informed data", "Random Forest, tuned"):
        assert not any(re.search(pat, ok, re.I) for pat in PROHIBITED), ok


def test_term_source_labels_added_in_phase2a_corrections_are_clean():
    for s in rel.all_user_facing_strings():
        assert rel.violations(s) == [], s[:80]
    app = (ROOT / "app.py").read_text()
    # no user-visible string literal in app.py mentions v2 / synthetic (internal identifiers and comments are exempt)
    for m in re.finditer(r'(?:st\.(?:caption|markdown|info|warning|error|success|subheader|header|write|title|button|download_button|'
                         r'expander|radio|selectbox|metric)\(\s*f?)(["\'])(.*?)\1', app):
        lit = m.group(2)
        assert not re.search(r"synthetic|\bv2\b|models_v2|v2_validation", lit, re.I), lit[:100]


# =============================================================================== stored run counts / ranges / SD
def _stored(protocol):
    return json.load(open(ROOT / "outputs" / "v2_validation" / "validation_summary.json"))["protocols"][protocol]["results"]


def _by_display(res):
    return {rel.display_model_name(k): k for k in res}


def test_runs_protocol_table_counts_range_and_sd_equal_the_stored_runs_of_that_protocol():
    protos = ["grade_6fold", "grade_LOGO", "category_LOCO_nocat", "category_LOCO_unkcat"]
    for i, proto in enumerate(protos):
        res = _stored(proto); keymap = _by_display(res)
        for metric in ("R2", "MAE"):
            f = [x for x in _scenarios()[f"v2_protocol_{i}_{metric}"]["frames"] if "Runs (this protocol)" in x.columns][0]
            for disp, row in f.iterrows():
                blk = res[keymap[disp]]
                runs = rel.stored_runs(blk)
                assert int(row["Runs (this protocol)"]) == len(blk["seeds"]) == len(runs), (proto, disp)
                sd_cols = [c for c in f.columns if c.endswith("SD across runs")]
                rg_cols = [c for c in f.columns if c.endswith("range across runs")]
                assert bool(sd_cols) == (metric == "R2") and bool(rg_cols) == (metric == "R2")
                for c in sd_cols + rg_cols:
                    if len(runs) == 1:
                        assert row[c] == rel.NA_SINGLE_RUN, (proto, disp, c, row[c])
                    else:
                        assert row[c] != rel.NA_SINGLE_RUN and str(row[c]) not in ("0", "0.0", "0.000"), (proto, disp, c)


def test_runs_counts_are_never_combined_across_protocols():
    counts = {p: {k: len(v["seeds"]) for k, v in _stored(p).items()}
              for p in ("grade_6fold", "grade_LOGO", "category_LOCO_nocat", "category_LOCO_unkcat")}
    assert counts["grade_6fold"]["RandomForest"] == 5 and counts["grade_6fold"]["RandomForest_tuned"] == 2
    assert counts["grade_LOGO"]["RandomForest"] == 1 and counts["category_LOCO_nocat"]["RandomForest"] == 1
    shown = {}
    for i, p in enumerate(counts):
        f = [x for x in _scenarios()[f"v2_protocol_{i}_R2"]["frames"] if "Runs (this protocol)" in x.columns][0]
        shown[p] = {k: int(f.loc[d, "Runs (this protocol)"]) for d, k in _by_display(_stored(p)).items()}
    assert shown == counts


def test_runs_main_comparison_table_uses_runs_of_the_same_stored_file_as_the_displayed_means():
    g = json.load(open(ROOT / "outputs" / "grouped_validation" / "grouped_validation_metrics.json"))["results"]
    f = [x for x in _scenarios()["perf_metric_R2"]["frames"] if "R2 (grade-wise 6-fold)" in x.columns][0]
    key = {rel.display_model_name(k): k for k in ("RandomForest", "GradientBoosting", "ANN_MLP")}
    for _, r in f.iterrows():
        m = key[r["Model"]]
        n6, nl = len(g["grouped_6fold"][m]["seeds"]), len(g["grouped_LOGO"][m]["seeds"])
        assert (r["Grade-wise 6-fold runs"], r["Grade-wise LOGO runs"]) == (n6, nl) and nl == 1 and n6 > 1
        runs6 = rel.stored_runs(g["grouped_6fold"][m]); t = r["Property"]
        assert r["Grade-wise 6-fold R2 SD across runs"] == f"{rel.run_sd(runs6, t):.3f}"
        assert abs(rel.run_sd(runs6, t) - g["grouped_6fold"][m]["summary"][t]["R2"]["std"]) < 1e-9   # equals the stored SD
        assert r["Grade-wise 6-fold R2 range across runs (min to max)"] == rel.run_range_text(runs6, t)
        assert r["Grade-wise LOGO R2 SD across runs"] == rel.NA_SINGLE_RUN
        assert r["Grade-wise LOGO R2 range across runs (min to max)"] == rel.NA_SINGLE_RUN


def test_runs_chart_has_error_bars_only_for_multi_run_protocol():
    ch = [c for c in _scenarios()["perf_metric_R2"]["charts"] if str(c["layout"].get("title", {}).get("text", "")).startswith("R2 by protocol")][0]
    assert ch["data"]
    for tr in ch["data"]:
        xs = tr["x"]; err = _decode(tr["error_y"]["array"])
        for x, e in zip(xs, err):
            if "leave-one-grade-out" in x:
                assert e is None or (isinstance(e, float) and np.isnan(e)), (tr.get("name"), x, e)    # no error bar
            else:
                assert e is not None and not np.isnan(e) and e > 0, (tr.get("name"), x, e)
    for metric in ("MAE", "RMSE"):
        chm = [c for c in _scenarios()[f"perf_metric_{metric}"]["charts"]
               if str(c["layout"].get("title", {}).get("text", "")).startswith(f"{metric} by protocol")][0]
        assert all("error_y" not in tr or not tr["error_y"] or not tr["error_y"].get("array") for tr in chm["data"])


def test_runs_headline_comparison_shows_separate_counts_for_original_and_tuned_models():
    g6 = _stored("grade_6fold")
    f = [x for x in _scenarios()["initial"]["frames"] if "Runs (original model)" in x.columns][0]
    inv = {v: k for k, v in {k: rel.display_model_name(k) for k in g6}.items()}
    for _, r in f.iterrows():
        assert r["Runs (original model)"] == len(g6[inv[r["Original model"]]]["seeds"]) == 5
        assert r["Runs (tuned model)"] == len(g6[inv[r["Tuned model"]]]["seeds"]) == 2


def test_runs_generated_figure_script_draws_no_error_bar_for_single_run():
    import tempfile
    import matplotlib.container
    import make_gradewise_figure as mg
    src = (ROOT / "src" / "make_gradewise_figure.py").read_text()
    assert 'len(blk["seeds"]) > 1' in src and "yerr=sds" not in src
    with tempfile.TemporaryDirectory() as d:
        out = mg.main(out=Path(d) / "f.png")
        assert out.exists() and out.stat().st_size > 5000


if __name__ == "__main__":
    import traceback
    fails = 0
    for name, fn in sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)):
        try:
            fn(); print("PASS", name)
        except Exception:
            fails += 1; print("FAIL", name); traceback.print_exc()
    print(f"\n{'ALL PASSED' if not fails else str(fails) + ' FAILED'}"); sys.exit(1 if fails else 0)
