"""Focused tests for the safe-upgrade pass (recommendations, paths, predictions, destructive scripts).

Run from anywhere:  python tests/test_upgrade.py      (or: pytest tests/test_upgrade.py)
Every test that could write anything works on a throw-away COPY of the project in a temp directory,
so the real data/, models/ and outputs/ are never written to.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

PROTECTED = ["data/materials_dataset.csv", "models/RandomForest.joblib", "models/GradientBoosting.joblib",
             "models/ANN_MLP.joblib", "models/scaler.joblib", "models/encoders.joblib",
             "outputs/model_metrics.json", "outputs/best_model.txt",
             "outputs/AUTOMATED_VERIFICATION_REPORT.md", "outputs/AUTOMATED_VERIFICATION_REPORT_PHASE2.md"]


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _project_copy():
    """Copy of the runnable project (no docs/presentation) in a temp dir."""
    tmp = Path(tempfile.mkdtemp(prefix="proj_copy_"))
    dst = tmp / "project"
    shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns("docs", "presentation", "day1_audit", "__pycache__"))
    return tmp, dst


# ------------------------------------------------------------------ Fix 1: recommendations
def test_recommend_default_returns_one_row_per_grade():
    from recommend import recommend_materials
    r, err = recommend_materials(min_tensile=300, min_yield=200, max_density=5.0, max_cost=15, top_n=10)
    assert err is None and len(r) > 1
    assert r["Material_Name"].is_unique, r["Material_Name"].tolist()
    assert list(r["Match_Score"]) == sorted(r["Match_Score"], reverse=True)


def test_recommend_unique_grades_false_keeps_original_behaviour():
    from recommend import recommend_materials
    kw = dict(min_tensile=300, min_yield=200, max_density=5.0, max_cost=15, top_n=10)
    old, _ = recommend_materials(unique_grades=False, **kw)
    assert len(old) == 10 and not old["Material_Name"].is_unique  # the original defect is still reproducible on request
    new, _ = recommend_materials(**kw)
    # same best row, and scores for the surviving rows are identical to the original scoring (normalization untouched)
    assert new.iloc[0]["Material_ID"] == old.iloc[0]["Material_ID"]
    full, _ = recommend_materials(unique_grades=False, top_n=1000, **{k: v for k, v in kw.items() if k != "top_n"})
    score = full.set_index("Material_ID")["Match_Score"]
    for _, row in new.iterrows():
        assert score[row["Material_ID"]] == row["Match_Score"]
        # it is the best-scoring row of its grade
        assert row["Match_Score"] == full[full["Material_Name"] == row["Material_Name"]]["Match_Score"].max()


def test_recommend_empty_result_message_unchanged():
    from recommend import recommend_materials
    r, err = recommend_materials(min_tensile=10 ** 6)
    assert r.empty and err == "No materials satisfy the given constraints."


# ------------------------------------------------------------------ Fix 2: launch-directory independence
def test_modules_work_from_another_working_directory():
    code = ("import sys; sys.path.insert(0, %r); import recommend, feedback_system, train_models, os\n"
            "r, e = recommend.recommend_materials(top_n=3); assert e is None and len(r) == 3\n"
            "assert os.path.isabs(feedback_system.FEEDBACK_LOG_PATH) and os.path.exists(feedback_system.FEEDBACK_LOG_PATH)\n"
            "assert os.path.isabs(train_models.MODELS_DIR)\nprint('OK')" % str(ROOT / "src"))
    out = subprocess.run([sys.executable, "-c", code], cwd=tempfile.gettempdir(), capture_output=True, text=True)
    assert out.returncode == 0 and "OK" in out.stdout, out.stderr[-600:]


def test_dashboard_runs_from_another_working_directory():
    from streamlit.testing.v1 import AppTest
    cwd = os.getcwd()
    os.chdir(tempfile.gettempdir())
    try:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
        assert not at.exception, [e.value for e in at.exception]
        assert len(at.tabs) == 7
    finally:
        os.chdir(cwd)


# ------------------------------------------------------------------ Fix 4: predictions
def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()


def test_prediction_sliders_stay_inside_dataset_ranges():
    df = pd.read_csv(ROOT / "data" / "materials_dataset.csv")
    at = _app()
    cols = {"Density (g/cm3)": "Density_g_cm3", "Melting Point (C)": "Melting_Point_C",
            "Max Service Temperature (C)": "Max_Service_Temp_C", "Cost (USD/kg)": "Cost_USD_per_kg",
            "Machinability Index (1-10)": "Machinability_Index_1to10",
            "Sustainability Score (0-100)": "Sustainability_Score_0to100"}
    seen = 0
    for sl in at.slider:
        if sl.label in cols:
            c = cols[sl.label]
            assert df[c].min() - 1e-9 <= sl.min and sl.max <= df[c].max() + 1e-9, (sl.label, sl.min, sl.max)
            assert sl.min <= sl.value <= sl.max
            seen += 1
    assert seen == 6


def test_negative_prediction_is_shown_raw_and_flagged():
    at = _app()
    sel = {s.label: s for s in at.selectbox}
    sl = {s.label: s for s in at.slider}
    sel["Material Category"].set_value("Composite")
    sl["Density (g/cm3)"].set_value(8.06)
    sl["Melting Point (C)"].set_value(1422)
    sl["Max Service Temperature (C)"].set_value(232)
    sl["Cost (USD/kg)"].set_value(21.8)
    sel["Corrosion Resistance"].set_value("Low")
    sl["Machinability Index (1-10)"].set_value(6.1)
    sl["Sustainability Score (0-100)"].set_value(80)
    sel["Recyclability"].set_value("Yes")
    sel["Model"].set_value("ANN_MLP")
    at = at.run()
    at = [b for b in at.button if b.label == "Predict Properties"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    tbl = at.table[0].value
    hb = tbl[tbl["Property"] == "Hardness_HB"].iloc[0]
    assert float(hb["Predicted Value"]) < 0, hb            # raw negative value preserved, NOT clamped to 0
    assert "NEGATIVE" in hb["Plausibility"]
    assert any("Physically implausible" in str(w.value) and "Hardness" in str(w.value) for w in at.warning)
    assert any("NOT validated for unseen materials" in str(w.value) for w in at.warning)  # original warning kept


def test_missing_scaler_is_handled_gracefully():
    # Runs in a fresh interpreter: Streamlit's cache_resource is process-wide and would otherwise leak the
    # already-loaded scaler from earlier AppTest runs into this one.
    tmp, dst = _project_copy()
    try:
        (dst / "models" / "scaler.joblib").unlink()
        code = (
            "import warnings; warnings.filterwarnings('ignore')\n"
            "from streamlit.testing.v1 import AppTest\n"
            "at = AppTest.from_file('app.py', default_timeout=300).run()\n"
            "assert not at.exception, [e.value for e in at.exception]\n"
            "warns = ' '.join(str(w.value) for w in at.warning)\n"
            "assert \"'scaler' could not be loaded\" in warns and 'file not found' in warns, warns\n"
            "assert 'scaler and/or label encoders are missing' in warns, warns\n"
            "assert not [b for b in at.button if b.label == 'Predict Properties']\n"
            "print('OK')\n")
        out = subprocess.run([sys.executable, "-c", code], cwd=dst, capture_output=True, text=True)
        assert out.returncode == 0 and "OK" in out.stdout, (out.stdout + out.stderr)[-800:]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ Fix 5: destructive scripts
def test_train_models_requires_force_flag():
    tmp, dst = _project_copy()
    try:
        before = {r: _sha(dst / r) for r in PROTECTED}
        out = subprocess.run([sys.executable, "src/train_models.py"], cwd=dst, capture_output=True, text=True)
        assert out.returncode != 0 and "--force-retrain" in (out.stderr + out.stdout)
        out = subprocess.run([sys.executable, "-c",
                              "import sys; sys.path.insert(0,'src'); import train_models as t; t.train_all_models()"],
                             cwd=dst, capture_output=True, text=True)
        assert out.returncode != 0 and "Refusing to retrain" in out.stderr
        assert {r: _sha(dst / r) for r in PROTECTED} == before
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_train_models_hyperparameters_unchanged():
    src = (ROOT / "src" / "train_models.py").read_text()
    for needle in ["RandomForestRegressor(n_estimators=150, max_depth=14, random_state=42)",
                   "learning_rate=0.05", "n_estimators=300", "hidden_layer_sizes=(64, 32)", "max_iter=2000"]:
        assert needle in src, needle


def test_verification_report_is_opt_in_and_uses_new_filename():
    tmp, dst = _project_copy()
    try:
        hist = dst / "outputs" / "AUTOMATED_VERIFICATION_REPORT_PHASE2.md"
        h0, new = _sha(hist), dst / "outputs" / "AUTOMATED_VERIFICATION_REPORT_POST_UPGRADE.md"
        r = subprocess.run([sys.executable, "run_full_verification.py", "--skip-streamlit"], cwd=dst,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-800:]
        assert _sha(hist) == h0 and not new.exists()
        r = subprocess.run([sys.executable, "run_full_verification.py", "--skip-streamlit", "--write-report"],
                           cwd=dst, capture_output=True, text=True)
        assert r.returncode == 0 and new.exists() and _sha(hist) == h0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_requirements_pin_scikit_learn():
    lines = [l.strip() for l in (ROOT / "requirements.txt").read_text().splitlines()]
    assert "scikit-learn==1.8.0" in lines


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", name, repr(e)[:400])
    print(f"\n{fails} failure(s)")
    sys.exit(1 if fails else 0)
