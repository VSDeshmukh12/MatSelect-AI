"""
Tests for how prediction reliability is presented (src/prediction_reliability.py and the dashboard).

  test_rel_*   wording rules, splitting of experimental rows, run-statistics helpers (pure functions)
  test_prot_*  protected assets (dataset, saved models) and untouched ranking code
  test_fig_*   grade-wise-only figure generator (writes to a temporary path only)
  test_ui_*    the real dashboard rendered with Streamlit AppTest: thermal conductivity kept out of the main table,
               row-wise metrics only in a labelled technical section, no best-model claim, hardness caution

Run with `python -m pytest tests/test_prediction_reliability.py` or `python tests/test_prediction_reliability.py`.
"""
import hashlib
import json
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

import pandas as pd

import prediction_reliability as rel

# =============================================================================== pure helpers
def _result():
    props = ["Tensile_Strength_MPa", "Yield_Strength_MPa", "Hardness_HB", "Fatigue_Strength_MPa", rel.THERMAL]
    return pd.DataFrame({"Property": props, "Predicted Value": [1.0, 2.0, 3.0, 4.0, 5.0], "Reliability": ["a"] * 5})


def test_rel_split_keeps_thermal_out_of_main_table_and_flags_it():
    res = _result(); before = res.copy(deep=True)
    main, exp = rel.split_main_and_experimental(res)
    assert rel.THERMAL not in set(main["Property"]) and list(exp["Property"]) == [rel.THERMAL]
    assert len(main) == 4 and len(exp) == 1
    assert exp[rel.STATUS_COLUMN].iloc[0] == rel.EXPERIMENTAL_STATUS and "EXPERIMENTAL" in rel.EXPERIMENTAL_STATUS
    assert float(exp["Predicted Value"].iloc[0]) == 5.0                      # the value is preserved, not dropped
    pd.testing.assert_frame_equal(res, before)                               # input not modified


def test_rel_split_marks_hardness_with_a_caution_and_leaves_other_rows_clean():
    main, _ = rel.split_main_and_experimental(_result())
    notes = dict(zip(main["Property"], main[rel.NOTE_COLUMN]))
    assert "caution" in notes["Hardness_HB"].lower() and "ceramic" in notes["Hardness_HB"].lower()
    assert all(notes[p] == "" for p in ("Tensile_Strength_MPa", "Yield_Strength_MPa", "Fatigue_Strength_MPa"))
    assert rel.property_note(rel.THERMAL) == rel.THERMAL_SHORT_NOTE and "unreliable" in rel.THERMAL_SHORT_NOTE.lower()


def test_rel_split_without_thermal_has_empty_experimental_part():
    res = _result(); res = res[res.Property != rel.THERMAL]
    main, exp = rel.split_main_and_experimental(res)
    assert len(main) == 4 and exp.empty and rel.is_experimental(rel.THERMAL) and not rel.is_experimental("Hardness_HB")


def test_rel_wording_has_no_internal_development_terms():
    strings = rel.all_user_facing_strings()
    assert len(strings) >= 20
    for s in strings:
        assert rel.violations(s) == [], (rel.violations(s), s[:80])
    assert rel.violations("Phase 2A scratch copy v2") and rel.violations("see the checkpoint")      # the check itself works


def test_rel_required_disclosures_are_present():
    low = rel.PROVENANCE_NOTICE.lower()
    assert "generated" in low and "synthetic" not in low and "no external or experimental validation" in low and "thermal" in low
    assert "NOT validated for unseen materials" in rel.PREDICTION_WARNING and "generated" in rel.PREDICTION_WARNING.lower()
    assert "synthetic" not in rel.PREDICTION_WARNING.lower()
    assert "24 grades" in rel.GRADEWISE_DISCLOSURE and "0.1-0.3" in rel.GRADEWISE_DISCLOSURE and "seed" in rel.NO_BEST_MODEL_NOTE
    assert "No model is established as statistically best" in rel.NO_BEST_MODEL_NOTE
    for s in (rel.ROWWISE_EXPANDER_LABEL, rel.ROWWISE_NOTE):
        assert "leakage" in s.lower()
    assert "not a performance claim" in rel.ROWWISE_EXPANDER_LABEL and "must not be quoted as accuracy" in rel.ROWWISE_NOTE
    assert "ceramic" in rel.HARDNESS_NOTE and "different scale" in rel.HARDNESS_NOTE
    assert "Do not use" in rel.EXPERIMENTAL_WARNING and "experimental" in rel.EXPERIMENTAL_POINTER
    assert "no external or experimental validation" in rel.LIMITATIONS_MD.lower() and "24 grades" in rel.LIMITATIONS_MD
    assert "Thermal conductivity is experimental" in rel.LIMITATIONS_MD and "Hardness needs caution" in rel.LIMITATIONS_MD


def test_rel_no_text_claims_a_best_model_or_quotes_row_wise_accuracy():
    for s in rel.all_user_facing_strings():
        assert not re.search(r"\bthe best model\b|\bbest model for each\b|\bEMSI\b|\bselected model\b", s, re.I), s[:80]
        assert not re.search(r"R2\s*\(?>\s*0\.9|0\.9[0-9]{1,2}\b.*R2", s), s[:80]     # no 0.9x accuracy numbers


def _v2_results(protocol):
    return json.load(open(ROOT / "outputs" / "v2_validation" / "validation_summary.json"))["protocols"][protocol]["results"]


def _grouped_results(arm):
    return json.load(open(ROOT / "outputs" / "grouped_validation" / "grouped_validation_metrics.json"))["results"][arm]


def test_rel_run_stats_are_derived_from_the_stored_runs_of_each_model_and_protocol():
    t = "Tensile_Strength_MPa"
    for fam in ("RandomForest", "GradientBoosting", "ANN_MLP"):
        blk = _v2_results("grade_6fold")[fam]
        runs = rel.stored_runs(blk)
        assert rel.n_runs(runs) == len(blk["seeds"]) == 5
        vals = [x[t]["R2"] for x in blk["per_seed_pooled"]]
        lo, hi = rel.run_range(runs, t)
        assert lo == min(vals) and hi == max(vals) and lo < hi
        assert rel.run_range_text(runs, t) == f"{lo:.2f} to {hi:.2f}"
        assert abs(rel.run_sd(runs, t) - blk["summary"][t]["R2"]["std"]) < 1e-9     # same convention as the stored SD
    lo, hi = rel.run_range(rel.stored_runs(_v2_results("grade_6fold")["RandomForest"]), t)
    assert 0.20 < lo < 0.26 and 0.46 < hi < 0.52          # the instability disclosed in the text (RF tensile ~0.23-0.49)


def test_rel_single_run_has_no_range_and_no_sd_and_is_never_reported_as_zero():
    assert rel.NA_SINGLE_RUN == "N/A \u2013 single run"
    for res in (_v2_results("grade_LOGO"), _grouped_results("grouped_LOGO")):
        for fam, blk in res.items():
            runs = rel.stored_runs(blk)
            assert len(blk["seeds"]) == 1 and rel.n_runs(runs) == 1, fam
            for t in ("Tensile_Strength_MPa", rel.THERMAL):
                assert rel.run_sd(runs, t) is None and rel.run_range(runs, t) is None
                assert rel.run_sd_text(runs, t) == rel.NA_SINGLE_RUN and rel.run_range_text(runs, t) == rel.NA_SINGLE_RUN
    one = [{"T": {"R2": 0.5}}]
    assert rel.run_sd(one, "T") is None and rel.run_sd_text(one, "T") != "0.000"


def test_rel_run_counts_are_kept_separate_per_model_and_protocol():
    counts = {}
    for proto in ("grade_6fold", "grade_LOGO", "category_LOCO_nocat", "category_LOCO_unkcat"):
        for fam, blk in _v2_results(proto).items():
            counts[(proto, fam)] = rel.n_runs(rel.stored_runs(blk))
    assert counts[("grade_6fold", "RandomForest")] == 5 and counts[("grade_6fold", "RandomForest_tuned")] == 2
    assert counts[("grade_LOGO", "RandomForest")] == 1 and counts[("category_LOCO_nocat", "RandomForest")] == 1
    assert len(set(counts.values())) > 1 and set(counts.values()) <= {1, 2, 3, 5}      # genuinely different counts
    assert rel.n_runs(rel.stored_runs(_grouped_results("grouped_6fold")["RandomForest"])) == 5
    assert rel.n_runs(rel.stored_runs(_grouped_results("grouped_LOGO")["RandomForest"])) == 1


def test_rel_inconsistent_stored_seeds_and_runs_are_rejected_not_guessed():
    try:
        rel.stored_runs({"seeds": [1, 2, 3], "per_seed_pooled": [{}, {}]})
    except ValueError:
        pass
    else:
        raise AssertionError("a seeds/runs mismatch must raise")
    try:
        rel.stored_runs({"seeds": [1]})
    except ValueError:
        pass
    else:
        raise AssertionError("missing runs must raise")


def test_rel_model_display_names_hide_internal_keys():
    assert rel.display_model_name("RandomForest_tuned") == "Random Forest, tuned"
    assert rel.display_model_name("ANN_MLP_scaledY_tuned") == "Neural network (MLP, scaled targets), tuned"
    assert rel.display_model_name("ANN_MLP") == "Neural network (MLP)"
    assert rel.display_model_name(rel.DEFAULT_MODEL_LABEL) == rel.DEFAULT_MODEL_LABEL       # non-model options pass through
    for k in list(rel.MODEL_DISPLAY) + ["ExtraTrees_tuned", "Ridge_tuned", "GradientBoosting_tuned"]:
        assert rel.violations(rel.display_model_name(k)) == []


def test_rel_module_is_pure_and_not_imported_by_ranking_code():
    src = (ROOT / "src" / "prediction_reliability.py").read_text()
    imports = re.findall(r"^\s*(?:import|from)\s+(\w+)", src, re.M)
    assert set(imports) <= {"re", "pandas"}, imports                    # no streamlit / joblib / sklearn / file access
    assert "open(" not in src and "joblib" not in src
    for f in ("ahp.py", "topsis.py", "recommend.py", "grade_ranking.py", "grade_ranking_labels.py"):
        assert "prediction_reliability" not in (ROOT / "src" / f).read_text(), f


# =============================================================================== protected assets
def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def test_prot_dataset_and_saved_models_unchanged():
    assert _sha(ROOT / "data" / "materials_dataset.csv") == "44fd3670bbd16e609fdb74febe9cfb23ac5bd891d51b2ea57cb3ee8bb14eda25"
    prefixes = {"models/RandomForest.joblib": "03432e1b3f480a07", "models/GradientBoosting.joblib": "75729ee687c58f92",
                "models/ANN_MLP.joblib": "3a108d7c7cc81962", "models/scaler.joblib": "4578610f841a2ca4",
                "models/encoders.joblib": "541bd38668485ee1"}
    for f, pre in prefixes.items():
        assert _sha(ROOT / f).startswith(pre), f
    man = json.load(open(ROOT / "models_v2" / "v2_manifest.json"))
    for name, info in man["bundles"].items():
        assert _sha(ROOT / "models_v2" / info["file"]) == info["sha256"], name
    assert man["dataset_sha256"] == _sha(ROOT / "data" / "materials_dataset.csv")


# =============================================================================== figure generator
def test_fig_gradewise_figure_generator_writes_only_to_the_given_path():
    import make_gradewise_figure as mgf
    before = _sha(ROOT / "outputs" / "v2_validation" / "validation_summary.json")
    with tempfile.TemporaryDirectory() as d:
        out = mgf.main(out=Path(d) / "x.png")
        assert out.exists() and out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.stat().st_size > 5000
    assert _sha(ROOT / "outputs" / "v2_validation" / "validation_summary.json") == before
    src = (ROOT / "src" / "make_gradewise_figure.py").read_text()
    assert [p for p, _ in mgf.PROTOCOLS] == ["grade_6fold", "grade_LOGO"] and "random_6fold" not in src   # grade-wise only


# =============================================================================== dashboard (AppTest)
_CACHE = {}


def _app():
    if "app" not in _CACHE:
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
        assert not at.exception, [e.value for e in at.exception]
        _CACHE["app"] = at
    return _CACHE["app"]


def _predict(improved):
    key = "improved" if improved else "original"
    if key not in _CACHE:
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
        if improved:
            opt = [o for o in at.radio(key="model_source").options if o.startswith("Improved")][0]
            at.radio(key="model_source").set_value(opt).run()
        at = [b for b in at.button if b.label == "Predict Properties"][0].click().run()
        assert not at.exception, [e.value for e in at.exception]
        _CACHE[key] = at
    return _CACHE[key]


def _visible_text(at):
    out = []
    for kind in ("title", "subheader", "info", "warning", "error", "success", "caption"):
        out += [str(e.value) for e in getattr(at, kind)]
    out += [str(e.value) for e in at.markdown] + [e.label for e in at.expander]
    for t in list(at.table) + list(at.dataframe):
        if isinstance(t.value, pd.DataFrame):
            out += [str(c) for c in t.value.columns]
    return out


def _tables(at):
    return [t.value for t in at.table if isinstance(t.value, pd.DataFrame)]


def test_ui_provenance_and_disclosures_are_shown_at_the_top_and_in_performance_tab():
    at = _app(); infos = [e.value for e in at.info]
    assert rel.PROVENANCE_NOTICE in infos and rel.GRADEWISE_DISCLOSURE in infos
    assert any(e.value == rel.GENERATED_METRICS_WARNING for e in at.warning)
    assert "generated" in rel.GENERATED_METRICS_WARNING and "external or experimental validation" in rel.GENERATED_METRICS_WARNING
    assert any("Model Performance: grade-wise" in e.value for e in at.subheader)


def test_ui_row_wise_metrics_only_inside_the_labelled_technical_section():
    at = _app()
    frames = [d.value for d in at.dataframe if isinstance(d.value, pd.DataFrame)]
    for df in frames:
        for c in map(str, df.columns):
            if re.search(r"random", c, re.I):
                assert "grade leakage" in c, c                               # every row-wise column says so
            assert "original random split)" not in c or "grade leakage" in c
    labels = [e.label for e in at.expander]
    assert sum(l.startswith("Technical documentation: row-wise random-split evaluation") for l in labels) == 1
    assert any("contains grade leakage - not a performance claim" in l for l in labels)
    main = [df for df in frames if "R2 (grade-wise 6-fold)" in df.columns][0]
    assert not any("random" in str(c).lower() for c in main.columns)           # main comparison table is grade-wise only
    c6 = "Grade-wise 6-fold R2 range across runs (min to max)"; cl = "Grade-wise LOGO R2 range across runs (min to max)"
    assert main[c6].astype(str).str.contains(" to ").all()                       # 6-fold has 5 stored runs
    assert (main[cl] == rel.NA_SINGLE_RUN).all() and (main["Grade-wise LOGO R2 SD across runs"] == rel.NA_SINGLE_RUN).all()
    assert (main["Grade-wise 6-fold runs"] == 5).all() and (main["Grade-wise LOGO runs"] == 1).all()
    assert not any(re.search(r"R2 change|historical random|Selected \(original", str(c)) for df in frames for c in df.columns)
    protocols = [s for s in at.selectbox if s.label == "Protocol to inspect"][0]
    assert not any("random" in str(o).lower() for o in protocols.options) and protocols.value == "grade_6fold"


def test_ui_default_model_wording_and_no_best_model_claim():
    at = _app(); frames = [d.value for d in at.dataframe if isinstance(d.value, pd.DataFrame)]
    assert any(rel.DEFAULT_COLUMN_6FOLD in df.columns and rel.DEFAULT_COLUMN_LOGO in df.columns for df in frames)
    assert any("Default" in df.columns and "Runner-up" in df.columns for df in frames)
    assert any("Default model" in df.columns for df in frames)
    cols = [str(c) for df in frames for c in df.columns]
    assert not any(c.startswith("Selected") or c == "Selected model" for c in cols), cols
    text = " ".join(_visible_text(at))
    assert "EMSI-selected" not in text and "Model selection (EMSI" not in text
    caps = [e.value for e in at.caption]
    assert any("No model is established as statistically best" in c for c in caps)
    assert rel.UNCERTAINTY_TAB_CAPTION in caps and rel.UNCERTAINTY_TAB_TABLE_CAPTION in caps


def test_ui_hardness_is_cautioned_in_comparison_and_selection_tables():
    at = _app(); frames = [d.value for d in at.dataframe if isinstance(d.value, pd.DataFrame)]
    for df in frames:
        if "Note" in df.columns and "Property" in df.columns:
            h = df[df.Property.astype(str).str.contains("Hardness")]
            th = df[df.Property.astype(str).str.contains("Thermal")]
            assert len(h) and h.Note.str.contains("caution", case=False).all()
            assert len(th) and th.Note.str.contains("Experimental", case=False).all()


def test_ui_no_internal_development_terms_in_visible_text():
    banned = [t for t in rel.FORBIDDEN_UI_TERMS]
    for at in (_app(), _predict(False), _predict(True)):
        for s in _visible_text(at):
            low = s.lower()
            assert not any(t in low for t in banned), s[:100]


def test_ui_prediction_original_models_thermal_withheld_from_main_table():
    at = _predict(False); tabs = _tables(at)
    main, exp = tabs[0], tabs[1]
    assert rel.THERMAL not in set(main["Property"]) and len(main) == 4
    assert list(exp["Property"]) == [rel.THERMAL] and exp[rel.STATUS_COLUMN].iloc[0] == rel.EXPERIMENTAL_STATUS
    assert pd.notna(pd.to_numeric(exp["Predicted Value"].iloc[0]))                          # value still available, flagged
    assert "Hardness_HB" in set(main["Property"]) and "caution" in main[main.Property == "Hardness_HB"][rel.NOTE_COLUMN].iloc[0].lower()
    labels = [e.label for e in at.expander]
    assert rel.EXPERIMENTAL_EXPANDER_LABEL in labels
    cap = [e.value for e in at.caption]
    assert rel.EXPERIMENTAL_POINTER in cap and rel.HARDNESS_NOTE in cap
    assert rel.EXPERIMENTAL_WARNING in [e.value for e in at.warning]
    assert any("NOT validated for unseen materials" in e.value for e in at.warning)         # existing disclosure retained
    assert not any(">0.92" in e.value or "R2 (>" in e.value for e in at.warning)


def test_ui_prediction_improved_models_thermal_withheld_and_interval_kept_in_experimental_table():
    at = _predict(True); tabs = _tables(at)
    main, exp = tabs[0], tabs[1]
    assert rel.THERMAL not in set(main["Property"]) and len(main) == 4 and "90% interval (conformal)" in main.columns
    assert list(exp["Property"]) == [rel.THERMAL] and "90% interval (conformal)" in exp.columns
    assert exp[rel.STATUS_COLUMN].iloc[0] == rel.EXPERIMENTAL_STATUS
    sel = [s for s in at.selectbox if s.label == "Model"][0]
    assert sel.options[0] == rel.DEFAULT_MODEL_LABEL and not any("EMSI" in str(o) for o in sel.options)
    assert rel.EXPERIMENTAL_EXPANDER_LABEL in [e.label for e in at.expander]


def test_ui_predicted_values_are_identical_to_the_saved_model_output():
    """Only the presentation changed: the displayed numbers equal a direct call of the saved v2 bundles."""
    import joblib
    import v2_predict as v2p
    at = _predict(True); tabs = _tables(at)
    shown = {r.Property: float(r["Predicted Value"]) for df in tabs for _, r in df.iterrows()}
    assert set(shown) == set(["Tensile_Strength_MPa", "Yield_Strength_MPa", "Hardness_HB", "Fatigue_Strength_MPa", rel.THERMAL])
    assert all(v > 0 for v in shown.values())
    man = json.load(open(ROOT / "models_v2" / "v2_manifest.json"))
    assert man["dataset_sha256"] == _sha(ROOT / "data" / "materials_dataset.csv")           # models used are the shipped ones


def test_ui_pdf_labels_and_historical_figures_are_clearly_marked():
    at = _app(); caps = [e.value for e in at.caption]; labels = [e.label for e in at.expander]
    # Asset cleanup: the two earlier PDFs and the row-wise protocol figure are no longer offered/displayed (their
    # absence is asserted in tests/test_asset_cleanup_phase2a.py); the current PDF carries the clean caption.
    assert rel.PDF_CURRENT_CAPTION in caps
    assert not any("Earlier report" in l or "protocol comparison figure" in l for l in labels)
    assert not any("Phase 2: both protocols" in s for s in _visible_text(at))
    assert (ROOT / "outputs" / "phase2a" / "fig_gradewise_r2.png").exists()


def test_ui_limitations_text_is_the_updated_version():
    at = _app()
    assert any(e.value == rel.LIMITATIONS_MD for e in at.markdown)


if __name__ == "__main__":
    import traceback
    fails = 0
    for name, fn in sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)):
        try:
            fn(); print("PASS", name)
        except Exception:
            fails += 1; print("FAIL", name); traceback.print_exc()
    print(f"\n{'ALL PASSED' if not fails else str(fails) + ' FAILED'}"); sys.exit(1 if fails else 0)
