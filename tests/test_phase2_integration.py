"""
Phase 2 integration tests. Run from the project root:
    python tests/test_phase2_integration.py        (plain-assert runner; also works with pytest)

Covers: preservation of originals, EMSI protocol handling and reproducibility, metric-loader fidelity,
negative R2 retained, uncertainty-claim corrections, module imports, AHP-TOPSIS / sensitivity / risk-aware /
feedback-load still working, PDF content, Streamlit AppTest smoke.
"""
import hashlib
import importlib
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import metrics_protocols as mp  # noqa: E402
import model_selection as ms  # noqa: E402

GV = ROOT / "outputs" / "grouped_validation"

# Files from the Phase 1 manifest that Phase 2 intentionally modified (documented in PHASE2_CHANGELOG.md).
PHASE2_MODIFIED = {
    "./app.py", "./README.md", "./run_full_verification.py",
    "./src/make_plots.py", "./src/model_selection.py", "./src/uncertainty.py", "./src/risk_ranking.py", "./src/generate_report.py",
    "./CODE_RECONSTRUCTION_STATUS.md",
    # UPGRADE (post-Phase-2 safe-upgrade pass): intentionally changed source/dependency files. See tests/test_upgrade.py,
    # which verifies that data/, models/ and outputs/ (everything hash-pinned below) remain unchanged.
    "./requirements.txt", "./src/recommend.py", "./src/feedback_system.py", "./src/train_models.py",
    # PHASE 1 (ranking validation): input validation only in ahp.py / topsis.py / recommend.py (top_n guard);
    # numerical output verified identical (tests/test_p1_ranking_validation.py + PHASE1_REPORT.md).
    "./src/ahp.py", "./src/topsis.py",
}
# Files created by Phase 2 inside the Phase-1-manifest area (they didn't exist in Phase 1 -> not in manifest).


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------- preservation ----------------
def test_original_metrics_json_unchanged():
    assert mp.original_metrics_unchanged()
    manifest = {l.split("  ", 1)[1]: l.split("  ", 1)[0]
                for l in (GV / "PHASE1_SHA256_MANIFEST.txt").read_text().splitlines()}
    assert _sha(ROOT / "outputs/model_metrics.json") == manifest["./outputs/model_metrics.json"]


def test_all_unmodified_phase1_files_identical():
    changed = []
    for line in (GV / "PHASE1_SHA256_MANIFEST.txt").read_text().splitlines():
        h, rel = line.split("  ", 1)
        if rel in PHASE2_MODIFIED:
            continue
        f = ROOT / rel
        # UPGRADE: root-level .md audit documents are not shipped in the code-only package; skip those only.
        if not f.exists() and rel.endswith(".md") and rel.count("/") == 1:
            print("  (skipped: document not shipped)", rel)
            continue
        if not f.exists() or _sha(f) != h:
            changed.append(rel)
    assert not changed, f"unexpectedly changed: {changed}"


def test_models_dataset_and_original_pdf_untouched():
    for rel in ["data/materials_dataset.csv", "models/RandomForest.joblib", "models/GradientBoosting.joblib",
                "models/ANN_MLP.joblib", "models/scaler.joblib", "models/encoders.joblib",
                "outputs/model_metrics.json", "outputs/best_model.txt", "outputs/Material_Selection_Report.pdf",
                "src/preprocess.py"]:  # UPGRADE: src/train_models.py gained an explicit --force-retrain guard (see tests/test_upgrade.py)
        manifest = {l.split("  ", 1)[1]: l.split("  ", 1)[0]
                    for l in (GV / "PHASE1_SHA256_MANIFEST.txt").read_text().splitlines()}
        assert _sha(ROOT / rel) == manifest["./" + rel], rel


# ---------------- metric loaders ----------------
def test_loaders_match_raw_json_and_keep_negative_r2():
    raw = json.load(open(GV / "grouped_validation_metrics.json"))["results"]["grouped_6fold"]
    g = mp.load_grouped("grouped_6fold")
    for m in mp.MODELS:
        for t in mp.TARGETS:
            assert g[m][t]["R2"] == raw[m]["summary"][t]["R2"]["mean"]
    assert g["ANN_MLP"]["Thermal_Conductivity_W_mK"]["R2"] < 0  # negative value NOT clipped / hidden
    o = mp.load_original()
    assert o == json.load(open(ROOT / "outputs/model_metrics.json"))
    cmp = mp.comparison_table()
    assert len(cmp) == 15 and (cmp["R2 change (grade-wise minus original)"] < 0).all()


def test_reliability_labels():
    assert mp.reliability_label(-0.13) == "NO SKILL" and mp.reliability_label(0.0) == "NO SKILL"
    assert mp.reliability_label(0.06) == "VERY WEAK" and mp.reliability_label(0.4) == "WEAK"
    assert mp.reliability_label(0.7) == "MODEST"


# ---------------- EMSI ----------------
def test_emsi_historical_reproduces_original_selection():
    hist = ms.select_best_model_per_property(protocol="random_split_historical")
    assert hist == {"Tensile_Strength_MPa": "RandomForest", "Yield_Strength_MPa": "GradientBoosting",
                    "Hardness_HB": "GradientBoosting", "Fatigue_Strength_MPa": "RandomForest",
                    "Thermal_Conductivity_W_mK": "RandomForest"}
    # legacy call path (explicit original file) gives the same thing
    legacy = ms.select_best_model_per_property(ms.load_metrics("outputs/model_metrics.json")) \
        if (ROOT / "outputs/model_metrics.json").exists() and Path.cwd() == ROOT else hist
    assert legacy == hist


def test_emsi_default_is_grouped_and_reproducible():
    default = ms.select_best_model_per_property()
    assert default == ms.select_best_model_per_property(protocol="grouped")
    assert default == ms.select_best_model_per_property()  # deterministic
    assert default != ms.select_best_model_per_property(protocol="random_split_historical")
    # independent recomputation from the raw JSON
    raw = json.load(open(GV / "grouped_validation_metrics.json"))["results"]["grouped_6fold"]
    for t in mp.TARGETS:
        r2 = np.array([raw[m]["summary"][t]["R2"]["mean"] for m in mp.MODELS])
        mae = np.array([raw[m]["summary"][t]["MAE"]["mean"] for m in mp.MODELS])
        rmse = np.array([raw[m]["summary"][t]["RMSE"]["mean"] for m in mp.MODELS])
        n = lambda x, hb: (x - x.min()) / (x.max() - x.min()) if hb else (x.max() - x) / (x.max() - x.min())
        score = 0.5 * n(r2, True) + 0.25 * n(mae, False) + 0.25 * n(rmse, False)
        assert default[t] == mp.MODELS[int(score.argmax())], t


def test_emsi_flags():
    rep = ms.selection_report("grouped")
    th = rep["properties"]["Thermal_Conductivity_W_mK"]
    assert th["reliability_label"] in ("VERY WEAK", "NO SKILL") and th["tie_within_1SD"] is True
    assert ms.selection_report("random_split_historical")["properties"]["Hardness_HB"]["reliability_label"].startswith("N/A")


def test_emsi_selection_files_on_disk_match_code():
    for proto, fname in [("grouped", "emsi_selection_grouped.json"),
                         ("random_split_historical", "emsi_selection_random_split_historical.json")]:
        disk = json.load(open(GV / fname))
        assert disk == json.loads(json.dumps(ms.selection_report(proto)))


# ---------------- uncertainty ----------------
def test_uncertainty_not_claimed_calibrated():
    import uncertainty as u
    assert u._calibration_multiplier("Tensile_Strength_MPa") == (1.0, False)
    assert "NOT calibrated" in u.__doc__ and "width-calibrated from held-out RMSE" in u.__doc__  # corrected text
    import joblib
    try:
        rf = joblib.load(ROOT / "models/RandomForest.joblib")
    except Exception as e:  # noqa: BLE001
        print("  (skipped RF-based part:", type(e).__name__, ")")
        return
    sc = joblib.load(ROOT / "models/scaler.joblib")
    import pandas as pd
    X = sc.transform(pd.DataFrame(np.zeros((2, 9)) + sc.mean_, columns=list(sc.feature_names_in_)))
    out = u.predict_with_uncertainty(rf, X, mp.TARGETS)
    for t in ("Tensile_Strength_MPa", "Yield_Strength_MPa"):
        assert out[t]["calibrated"] is False and "Uncalibrated" in out[t]["interval_note"]
        assert (out[t]["lower"] <= out[t]["upper"]).all()


def test_coverage_file_supports_overconfidence_claim():
    cov = json.load(open(GV / "uncertainty_coverage.json"))
    g = [cov["grouped_6fold"][t]["coverage_mean"] for t in mp.TARGETS]
    assert max(g) < cov["nominal_coverage"]  # the docstring/report claim "below nominal" is true


# ---------------- other modules still work ----------------
def test_all_modules_import():
    for m in ["preprocess", "ahp", "topsis", "recommend", "model_selection", "application_profiles",
              "topsis_sensitivity", "uncertainty", "shap_explainer", "risk_ranking", "feedback_system",
              "closed_loop", "recommendation_explainer", "generate_report", "make_plots", "train_models",
              "metrics_protocols", "preprocess_grouped", "validate_grouped", "make_grouped_plots"]:
        importlib.import_module(m)


def test_ahp_topsis_sensitivity_riskaware_feedback():
    from application_profiles import get_profile_weights, BENEFIT_FLAGS, list_profiles
    from recommend import recommend_materials_ahp_topsis
    from topsis_sensitivity import sensitivity_analysis
    from risk_ranking import risk_aware_rank
    from recommendation_explainer import explain_ranking
    from feedback_system import load_feedback
    for prof in list_profiles():
        w, ahp = get_profile_weights(prof)
        assert abs(sum(w.values()) - 1) < 1e-6 and ahp["consistent"]
    w, _ = get_profile_weights("Automotive")
    ranked, dm, err = recommend_materials_ahp_topsis(w, top_n=8, max_density=np.inf, max_cost=np.inf)
    assert err is None and np.isfinite(ranked["Closeness_Coefficient"]).all()
    cand = dm.loc[ranked.index]
    _, summ = sensitivity_analysis(cand, w, BENEFIT_FLAGS)
    assert 0 <= summ["stability_rate"] <= 1
    lb = {"Tensile_Strength_MPa": cand["Tensile_Strength_MPa"].values * 0.9,
          "Yield_Strength_MPa": cand["Yield_Strength_MPa"].values * 0.9}
    rr, cmpd = risk_aware_rank(cand, w, BENEFIT_FLAGS, lb)
    assert "top1_changed" in cmpd and len(rr) == len(cand)
    explain_ranking(cand, w, BENEFIT_FLAGS, material_labels=ranked["Material_Name"].tolist())
    load_feedback()


def test_ranking_modules_do_not_depend_on_ml_metrics():
    for f in ["recommend.py", "topsis.py", "ahp.py", "application_profiles.py", "recommendation_explainer.py",
              "closed_loop.py", "feedback_system.py", "topsis_sensitivity.py"]:
        src = (ROOT / "src" / f).read_text()
        assert "model_metrics" not in src and "joblib" not in src and "grouped_validation" not in src, f


# ---------------- PDF ----------------
def test_phase2_pdf_content():
    pdf = ROOT / "outputs/Material_Selection_Report_Phase2.pdf"
    assert pdf.exists()
    txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True).stdout
    if not txt.strip():
        print("  (pdftotext unavailable; skipped text assertions)")
        return
    flat = " ".join(txt.split())
    # Phase 2A correction: the PDF (technical documentation, unchanged) keeps its generated-data disclosure.
    for needle in ["reference-informed generated records", "Leakage Audit", "Grade-wise", "Thermal conductivity is the weakest target",
                   "-0.133", "external or real-world validation", "uncalibrated", "NO SKILL",
                   "Conclusion and Limitations"]:
        assert needle.lower() in flat.lower(), needle
    for banned in ["R2 > 0.92 across all targets", "validates the feasibility", "RMSE-based calibration"]:
        assert banned not in flat
    assert _sha(ROOT / "outputs/Material_Selection_Report.pdf") == {
        l.split("  ", 1)[1]: l.split("  ", 1)[0]
        for l in (GV / "PHASE1_SHA256_MANIFEST.txt").read_text().splitlines()}["./outputs/Material_Selection_Report.pdf"]


def test_zz_imports_leave_original_artifacts_untouched():
    """Regression test: importing src.make_plots / src.generate_report must not rewrite artifacts."""
    for m in ["make_plots", "generate_report", "train_models"]:
        importlib.reload(importlib.import_module(m))
    manifest = {l.split("  ", 1)[1]: l.split("  ", 1)[0]
                for l in (GV / "PHASE1_SHA256_MANIFEST.txt").read_text().splitlines()}
    for rel in manifest:
        if rel.startswith("./outputs/") or rel.startswith("./models/"):
            assert _sha(ROOT / rel) == manifest[rel], rel


# ---------------- Streamlit ----------------
def test_streamlit_apptest_smoke():
    try:
        from streamlit.testing.v1 import AppTest
    except Exception as e:  # noqa: BLE001
        print("  (streamlit not installed; skipped)", e)
        return
    import os
    cwd = os.getcwd(); os.chdir(ROOT)
    try:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240).run()
        assert not at.exception, [e.value for e in at.exception]
        for metric in ("MAE", "RMSE", "R2"):
            at.radio(key="perf_metric").set_value(metric).run()
            assert not at.exception, (metric, [e.value for e in at.exception])
        text = " ".join(str(w.value) for w in at.warning) + " ".join(str(e.value) for e in at.error)
        # Phase 2A correction: user-facing disclosure word is "generated"; the dashboard never says "synthetic".
        assert "generated data" in text and "external or experimental validation" in text
        assert "synthetic" not in text.lower()
        assert any("Thermal conductivity" in str(e.value) for e in at.error)  # weak-result flag visible
    finally:
        os.chdir(cwd)


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", name, repr(e))
    print(f"\n{fails} failure(s)")
    sys.exit(1 if fails else 0)
