"""
Consistency + preservation tests for the v2 upgrade.
Run from the project root (after run_validation_v2.py, build_models_v2.py, make_v2_figures.py, make_v2_report.py):
    python tests/test_v2_consistency.py      (also works with pytest)

Checks
  * every ORIGINAL file (data, models, outputs, src, tests, ...) is byte-identical to the uploaded archive, except the
    two files intentionally edited (app.py, README.md) and mutable user data (outputs/feedback_log.csv);
  * the figures, the v2 PDF and the dashboard quote the SAME numbers as validation_summary.json (hash + values);
  * the stale claims removed in v2 do not reappear;
  * the v2 models load, predict, and their intervals bracket the prediction.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import metrics_v2 as m2  # noqa: E402

MANIFEST = ROOT / "outputs" / "v2_validation" / "ORIGINAL_FILES_SHA256.txt"
INTENTIONALLY_EDITED = {"app.py", "README.md",
                        # PHASE 1 (ranking validation): input validation only; numerics verified identical
                        "src/ahp.py", "src/topsis.py", "src/recommend.py",
                        # its own allow-list gained the Phase 1 files (the manifest pins this test file too)
                        "tests/test_phase2_integration.py"}
MUTABLE = {"outputs/feedback_log.csv"}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_original_files_byte_identical_except_documented_edits():
    changed, missing = [], []
    for line in MANIFEST.read_text().splitlines():
        h, rel = line.split("  ", 1)
        if rel in INTENTIONALLY_EDITED or rel in MUTABLE:
            continue
        f = ROOT / rel
        if not f.exists():
            missing.append(rel)
        elif _sha(f) != h:
            changed.append(rel)
    assert not missing, missing
    assert not changed, changed


def test_original_models_dataset_and_metrics_hash():
    pins = {"data/materials_dataset.csv": "44fd3670bbd16e609fdb74febe9cfb23ac5bd891d51b2ea57cb3ee8bb14eda25"}
    for rel, h in pins.items():
        assert _sha(ROOT / rel) == h
    # original models/ and v2 models live in different folders; no v2 file in models/
    assert not list((ROOT / "models").glob("*tuned*")) and not list((ROOT / "models").glob("*v2*"))
    assert sorted(p.name for p in (ROOT / "models").glob("*.joblib")) == [
        "ANN_MLP.joblib", "GradientBoosting.joblib", "RandomForest.joblib", "encoders.joblib", "scaler.joblib"]


def test_figures_built_from_current_summary():
    prov = json.loads((m2.V2_DIR / "figures" / "FIGURE_PROVENANCE_V2.json").read_text())
    assert prov["source_sha256"] == m2.summary_sha256()
    for f in prov["figures"]:
        assert (m2.V2_DIR / "figures" / f).stat().st_size > 10_000


def _pdf_text():
    pdf = ROOT / "outputs" / "Material_Selection_Report_v2_GroupedValidation.pdf"
    out = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    return re.sub(r"\s+", " ", out)


def test_pdf_quotes_summary_hash_and_headline_numbers():
    txt = _pdf_text()
    s = m2.load_summary()
    assert m2.summary_sha256()[:20] in txt
    hc = m2.headline_comparison(s)
    for _, r in hc.iterrows():
        for v in (r.gradewise_R2_best_original_model, r.gradewise_R2_best_tuned_model, r.mean_baseline_R2):
            assert f"{v:.3f}" in txt, (r.target, v)


def test_pdf_protocol_tables_match_summary():
    txt = _pdf_text()
    mt = m2.metrics_table()
    sub = mt[(mt.protocol == "grade_6fold")]
    for _, r in sub.iterrows():
        assert f"{r.R2:.2f} [{r.R2_ci_lo:.2f}, {r.R2_ci_hi:.2f}]" in txt, (r.family, r.target)


def test_emsi_unchanged_formula():
    import model_selection as ms
    met = m2.metrics_dict("grade_6fold", m2.SELECTION_FAMILIES)
    scores = ms.compute_emsi_scores(met)
    e = m2.emsi_selection("grade_6fold")
    for t in m2.TARGETS:
        assert e["properties"][t]["selected_family"] == max(scores[t], key=scores[t].get)
        assert ms.DEFAULT_METRIC_WEIGHTS == {"R2": 0.5, "MAE": 0.25, "RMSE": 0.25}


def test_stale_claims_removed_from_dashboard_and_readme():
    app = (ROOT / "app.py").read_text()
    readme = (ROOT / "README.md").read_text()
    for stale in ["leave-category-out not run", "No hyper-parameter tuning (original settings reused)"]:
        assert stale not in app, stale
    assert "README_V2.md" in readme and "models_v2" in readme


def test_v2_models_load_and_intervals_bracket_prediction():
    import v2_predict as v2p
    bundles, errors = v2p.load_bundles()
    assert not errors, errors
    assert set(bundles) == {"RandomForest_tuned", "GradientBoosting_tuned", "ExtraTrees_tuned", "Ridge_tuned",
                            "ANN_MLP_scaledY_tuned"}
    df = pd.read_csv(ROOT / "data" / "materials_dataset.csv")
    rows = df.sample(20, random_state=0)
    for fam, b in bundles.items():
        pred, lo, hi = v2p.predict(b, rows)
        assert pred.shape == (20, 5) and np.isfinite(pred).all()
        assert (lo < pred).all() and (pred < hi).all()
        assert (b["conformal_q_90_gradewise"] > 0).all()
    man = json.loads((ROOT / "models_v2" / "v2_manifest.json").read_text())
    assert man["dataset_sha256"] == _sha(ROOT / "data/materials_dataset.csv")
    for fam, info in man["bundles"].items():
        assert _sha(ROOT / "models_v2" / info["file"]) == info["sha256"]


def test_v2_in_sample_vs_conformal_q_are_consistent_with_summary():
    """The stored final-model q should be of the same order as the nested per-fold q (sanity, not equality)."""
    s = m2.load_summary()
    man = json.loads((ROOT / "models_v2" / "v2_manifest.json").read_text())
    for fam in ("RandomForest_tuned", "GradientBoosting_tuned"):
        qs = np.array(s["protocols"]["grade_6fold"]["results"][fam]["conformal_90"]["per_seed"][0]["q_per_fold"])  # folds x 5
        final = np.array(list(man["bundles"][fam]["conformal_q_90_gradewise"].values()))
        ratio = final / qs.mean(axis=0)
        assert ((ratio > 0.25) & (ratio < 4.0)).all(), (fam, ratio)


def test_dashboard_shows_v2_numbers_and_keeps_original_warnings():
    from streamlit.testing.v1 import AppTest
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
        assert not at.exception, [e.value for e in at.exception]
        # Tab 2 default (Alloy is not the first category, but every category must start without a range warning)
        for cat in ["Alloy", "Ceramic", "Composite", "Ferrous Metal", "Non-Ferrous Metal", "Polymer"]:
            at.selectbox[[s.label for s in at.selectbox].index("Material Category")].set_value(cat).run()
            at.button(key="load_grade").click().run()          # load the reference grade's values for this category
            assert not at.exception, (cat, [e.value for e in at.exception])
            warn = " ".join(str(w.value) for w in at.warning)
            assert "Outside the observed range" not in warn and "inside no single grade" not in warn.lower(), (cat, warn[:300])
        # the Alloy case explicitly + prediction still carries the original 'NOT validated' warning
        at.selectbox[[s.label for s in at.selectbox].index("Material Category")].set_value("Alloy").run()
        at.button(key="load_grade").click().run()
        b = [b for b in at.button if b.label == "Predict Properties"][0].click().run()
        assert not at.exception
        assert any("NOT validated for unseen materials" in str(w.value) for w in at.warning)
        # forcing an out-of-range Alloy input produces the explicit warning
        dens = [s for s in at.slider if s.label.startswith("Density")][0]
        dens.set_value(float(dens.min)).run()
        assert any("Outside the observed range of category 'Alloy'" in str(w.value) for w in at.warning)
        # Model Performance tab: v2 headline numbers appear in a dataframe and match the summary file
        s = m2.load_summary()
        hc = m2.headline_comparison(s)
        frames = [d.value for d in at.dataframe if isinstance(d.value, pd.DataFrame)]
        flat = " ".join(str(v) for fr in frames for v in fr.astype(str).values.ravel())
        for v in hc.gradewise_R2_best_tuned_model:
            assert f"{round(v, 3)}" in flat, v
        text = " ".join(str(c.value) for c in at.caption)
        assert m2.summary_sha256()[:16] in text
    finally:
        os.chdir(cwd)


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
