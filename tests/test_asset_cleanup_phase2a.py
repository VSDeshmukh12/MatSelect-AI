"""
Phase 2A asset-cleanup regression tests: which figures and PDFs the dashboard exposes, and what the clean
replacement assets contain.

  test_asset_*   dashboard exposure: the row-wise figure and the two earlier PDFs are not displayed/offered, the clean
                 interval-coverage figure and the clean PDF are
  test_fig_*     visible text of the displayed figures (matplotlib text objects of the replacement + OCR when available)
  test_pdf_*     text of the replacement PDF (pdftotext): no prohibited terminology, no row-wise results, same numbers
                 as the stored summary, disclosure kept, regenerable from source
  test_keep_*    existing functionality intact; protected original figures/PDFs byte-identical to the accepted baseline

The dashboard is observed by recording what app.py passes to st.image and st.download_button during real AppTest
runs. Nothing is clicked that writes files. Run with `python -m pytest tests/test_asset_cleanup_phase2a.py` or
`python tests/test_asset_cleanup_phase2a.py`.
"""
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(ROOT)

import matplotlib
matplotlib.use("Agg")

import prediction_reliability as rel
import test_ui_coverage_phase2a as cov      # shared AppTest scenario driver / prohibited-term list

CLEAN_FIG = ROOT.joinpath(*rel.CLEAN_INTERVAL_FIGURE_PARTS)
CLEAN_PDF = ROOT.joinpath(*rel.CLEAN_PDF_PARTS)
FIGDIR = ROOT / "outputs" / "v2_validation" / "figures"
ORIG_PDFS = {"v2": ROOT / "outputs" / "Material_Selection_Report_v2_GroupedValidation.pdf",
             "phase2": ROOT / "outputs" / "Material_Selection_Report_Phase2.pdf"}
HISTORICAL_PDF = ROOT / "outputs" / "Material_Selection_Report.pdf"
# SHA-256 of the protected originals in the accepted Phase 1B baseline (must never change)
PROTECTED = {
    "outputs/v2_validation/figures/fig_v2_r2_by_protocol.png": "2592bce1cb2cb1ac1f9450a567cb879e945dbc359f0460ce0e550d8036a24e39",
    "outputs/v2_validation/figures/fig_v2_interval_coverage.png": "7faeb63a195bb4cd1987f0e54a60e8196a520f4af331e158a0e060fbecfb80e6",
    "outputs/v2_validation/figures/fig_v2_tuned_vs_default.png": "bb14dc9f7432385bc581c9f4a21d758cc4120c7d66f5f2c161b5428f4cc74d0a",
    "outputs/Material_Selection_Report_v2_GroupedValidation.pdf": "d4c0c4f9f81754c6f6792eb48c832a8b377cf1b7624222ac69d32d6fae952df5",
    "outputs/Material_Selection_Report_Phase2.pdf": "6d258b84806ca6c99bc9df61acf2284cacfc9251bf6e9ef058c9931a232b49c8",
    "outputs/Material_Selection_Report.pdf": "9e74cf8a0eb04657b8403606d46823eb359bec110a102f1b83aa876a3fd38e8b",
}
INTERNAL_NAMES = r"RandomForest|GradientBoosting|ANN_MLP|ExtraTrees|MeanBaseline|_tuned|scaledY|Ridge_"
HAVE_TESSERACT = shutil.which("tesseract") is not None
HAVE_PDFTOTEXT = shutil.which("pdftotext") is not None


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _pdf_text(p):
    return subprocess.run(["pdftotext", "-layout", str(p), "-"], capture_output=True, text=True).stdout


def _ocr(p):
    return subprocess.run(["tesseract", str(p), "-", "--psm", "11"], capture_output=True, text=True).stdout


# =============================================================================== what the dashboard shows
_ASSETS = {}


def _observed_assets():
    """Paths passed to st.image / st.download_button by app.py over several real renders (recorded, not guessed)."""
    if _ASSETS:
        return _ASSETS
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    images, captions, downloads = [], [], []
    real_image, real_dl = st.image, st.download_button

    def rec_image(image, *a, **k):
        images.append(str(image)); captions.append(k.get("caption"))
        return real_image(image, *a, **k)

    def rec_dl(label, data=None, *a, **k):
        downloads.append((label, getattr(data, "name", None), k.get("file_name")))
        return real_dl(label, data, *a, **k)

    st.image, st.download_button = rec_image, rec_dl
    try:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
        assert not at.exception, [e.value for e in at.exception]
        for metric in ("MAE", "RMSE", "R2"):
            at.radio(key="perf_metric").set_value(metric).run()
        for i in range(len(at.selectbox(key="v2_protocol").options)):
            at.selectbox(key="v2_protocol").select_index(i).run()
        for i in range(len(at.selectbox(key="v2_cov_protocol").options)):
            at.selectbox(key="v2_cov_protocol").select_index(i).run()
        at.radio(key="model_source").set_value([o for o in at.radio(key="model_source").options if o.startswith("Improved")][0]).run()
        assert not at.exception, [e.value for e in at.exception]
    finally:
        st.image, st.download_button = real_image, real_dl
    _ASSETS.update(images=images, captions=captions, downloads=downloads)
    return _ASSETS


def _rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def test_asset_row_wise_figure_is_not_displayed_anywhere():
    a = _observed_assets()
    assert a["images"], "no images observed"
    assert not any("fig_v2_r2_by_protocol" in i for i in a["images"])
    src = (ROOT / "app.py").read_text()
    assert "fig_v2_r2_by_protocol" not in src and not any(n in src for n in ("ROWWISE_FIGURE_EXPANDER_LABEL", "ROWWISE_FIGURE_CAPTION"))
    for snap in cov._scenarios().values():                                   # including collapsed expanders
        assert not any("protocol comparison figure" in e or "random (leaky)" in e for e in snap["expanders"] + snap["captions"])


def test_asset_dashboard_uses_the_clean_interval_coverage_figure_and_not_the_original():
    a = _observed_assets()
    shown = {_rel(i) for i in a["images"]}
    assert "outputs/phase2a/fig_interval_coverage.png" in shown
    assert "outputs/v2_validation/figures/fig_v2_interval_coverage.png" not in shown
    assert rel.INTERVAL_FIGURE_CAPTION in a["captions"]
    assert "fig_v2_interval_coverage" not in (ROOT / "app.py").read_text()
    assert shown == {"outputs/phase2a/fig_gradewise_r2.png", "outputs/v2_validation/figures/fig_v2_tuned_vs_default.png",
                     "outputs/phase2a/fig_interval_coverage.png"}              # exactly these three figures


def test_asset_dashboard_does_not_offer_the_two_original_pdfs_for_download():
    a = _observed_assets()
    offered = {_rel(n) for _, n, _ in a["downloads"] if n}
    assert "outputs/Material_Selection_Report_v2_GroupedValidation.pdf" not in offered
    assert "outputs/Material_Selection_Report_Phase2.pdf" not in offered
    assert "outputs/phase2a/Material_Selection_Report_Grouped_Validation.pdf" in offered
    # final cleanup: the historical original PDF is no longer offered either; only the clean replacement is downloadable
    assert "outputs/Material_Selection_Report.pdf" not in offered
    assert offered == {"outputs/phase2a/Material_Selection_Report_Grouped_Validation.pdf"}
    labels = [l for l, _, _ in a["downloads"]]
    assert rel.PDF_CURRENT_BUTTON in labels and "Download earlier PDF report" not in labels
    for _, _, fname in a["downloads"]:
        assert not re.search(r"v2|Phase2|synthetic", fname or "", re.I), fname
    src = (ROOT / "app.py").read_text()
    for n in rel.WITHHELD_PDF_NAMES + rel.WITHHELD_FIGURE_NAMES:
        assert n.replace(".png", "") not in src, n
    assert "Material_Selection_Report.pdf" not in src and "ORIGINAL (historical)" not in src and "Historical report" not in src


def test_asset_current_pdf_button_and_caption_are_shown_in_the_dashboard():
    snap = cov._scenarios()["initial"]
    assert rel.PDF_CURRENT_BUTTON in snap["downloads"] and rel.PDF_CURRENT_CAPTION in snap["captions"]
    assert "row-wise" in rel.PDF_CURRENT_CAPTION.lower() and "not included" in rel.PDF_CURRENT_CAPTION.lower()


# =============================================================================== visible text of the figures
def _figure_texts(main, *a, **k):
    """Run a figure builder and return every visible matplotlib text string (titles, labels, ticks, legend, annotations)."""
    import matplotlib.figure
    import matplotlib.text
    texts = []
    real = matplotlib.figure.Figure.savefig

    def spy(self, *aa, **kk):
        texts.extend(t.get_text() for t in self.findobj(matplotlib.text.Text) if t.get_text().strip() and t.get_visible())
        return real(self, *aa, **kk)

    matplotlib.figure.Figure.savefig = spy
    try:
        main(*a, **k)
    finally:
        matplotlib.figure.Figure.savefig = real
    return texts


def test_fig_replacement_labels_have_no_prohibited_terms_or_internal_identifiers():
    import make_clean_figures as mf
    with tempfile.TemporaryDirectory() as d:
        texts = _figure_texts(mf.main, out=Path(d) / "f.png")
    assert len(texts) > 15
    blob = "\n".join(texts)
    for pat in cov.PROHIBITED:
        assert not re.search(pat, blob, re.I), (pat, blob[:200])
    assert not re.search(INTERNAL_NAMES, blob), re.findall(INTERNAL_NAMES, blob)
    assert "generated data" in blob and "Random Forest, tuned" in blob and "Gradient Boosting, tuned" in blob
    assert "nominal 0.90" in blob and "Grade-wise 6-fold" in blob


def test_fig_replacement_is_generated_by_the_script_from_stored_results_only():
    import make_clean_figures as mf
    src = (ROOT / "src" / "make_clean_figures.py").read_text()
    imports = set(re.findall(r"^\s*(?:import|from)\s+(\w+)", src, re.M))
    assert not ({"joblib", "sklearn", "train_models", "run_validation_v2", "validation_v2_core"} & imports), imports
    assert "fit(" not in src and "cross_val" not in src and "RandomForest" not in src.replace("RandomForest_tuned", "").replace('"RandomForest"', "")
    with tempfile.TemporaryDirectory() as d:
        out = mf.main(out=Path(d) / "f.png")
        assert out.exists() and out.stat().st_size > 5000
        assert [p.name for p in Path(d).iterdir()] == ["f.png"]              # writes only the requested file


def test_fig_replacement_plots_the_same_stored_coverage_values_as_the_original():
    """The replacement must carry exactly the stored numbers (no recomputation): compare the plotted line data."""
    import matplotlib.pyplot as plt
    import metrics_v2 as m2
    import make_clean_figures as mf
    captured = []
    real = __import__("matplotlib.figure", fromlist=["Figure"]).Figure.savefig

    def spy(self, *a, **k):
        captured.append([l.get_ydata().tolist() for ax in self.axes for l in ax.lines if len(l.get_ydata()) == 5])
        return real(self, *a, **k)

    import matplotlib.figure
    matplotlib.figure.Figure.savefig = spy
    try:
        with tempfile.TemporaryDirectory() as d:
            mf.main(out=Path(d) / "f.png")
    finally:
        matplotlib.figure.Figure.savefig = real
    ct = m2.conformal_table(m2.load_summary())
    cov_values = [round(v, 9) for lines in captured for ys in lines for v in ys]
    sub = ct[(ct.protocol == "grade_6fold") & (ct.family == "RandomForest_tuned") & (ct.interval == "grade-grouped conformal 90%")]
    for v in sub["coverage"]:
        assert round(float(v), 9) in cov_values


def test_fig_displayed_figures_have_no_prohibited_text_by_ocr():
    if not HAVE_TESSERACT:
        print("  (tesseract not available: OCR check skipped; labels verified from the generating code instead)")
        return
    for p in (CLEAN_FIG, ROOT / "outputs" / "phase2a" / "fig_gradewise_r2.png", FIGDIR / "fig_v2_tuned_vs_default.png"):
        txt = _ocr(p)
        assert len(txt) > 100, p
        for pat in cov.PROHIBITED:
            assert not re.search(pat, txt, re.I), (p.name, pat)
        assert not re.search(INTERNAL_NAMES, txt), (p.name, re.findall(INTERNAL_NAMES, txt))
    assert re.search(r"generated", _ocr(CLEAN_FIG), re.I)                       # the OCR really reads the figure
    # and it does detect the problems in the withheld originals (so the check above is meaningful)
    assert re.search(r"synthetic", _ocr(FIGDIR / "fig_v2_interval_coverage.png"), re.I)


# =============================================================================== the replacement PDF
def _flat(p):
    return " ".join(_pdf_text(p).split())


def test_pdf_replacement_text_has_no_prohibited_terminology():
    assert CLEAN_PDF.exists() and HAVE_PDFTOTEXT
    flat = _flat(CLEAN_PDF)
    assert len(flat.split()) > 1500
    for pat in cov.PROHIBITED + [r"\bEMSI\b", r"\.json", r"outputs/", r"\bseeds?\b"]:
        assert not re.search(pat, flat, re.I), (pat, re.search(pat, flat, re.I).group(0))
    assert not re.search(INTERNAL_NAMES, flat), re.findall(INTERNAL_NAMES, flat)
    assert "scaled targets" in flat and "Random Forest, tuned" in flat           # user-facing model names are used


def test_pdf_replacement_does_not_present_row_wise_results_as_decision_grade():
    import metrics_protocols as mp
    s = json.load(open(ROOT / "outputs" / "v2_validation" / "validation_summary.json"))
    flat = _flat(CLEAN_PDF)
    for bad in ("Random 6-fold", "random (leaky)", "leaky", "random_6fold", "Historical random-split", "R2 > 0.92"):
        assert bad.lower() not in flat.lower(), bad
    # every mention of a row-wise / random split is the explanatory statement that such scores are not reported
    for m in re.finditer(r"[^.]*\b(row-wise|random split)[^.]*\.", flat, re.I):
        assert re.search(r"not reported|must not be quoted|leakage", m.group(0), re.I), m.group(0)
    # no stored row-wise (random-split) score appears anywhere in the text
    vals = set()
    for fam, blk in s["protocols"].get("random_6fold", {}).get("results", {}).items():
        for t, d in blk["summary"].items():
            vals.add(f"{d['R2']['mean']:.3f}")
    for m, d in mp.load_original().items():
        for t, d2 in d.items():
            vals.add(f"{d2['R2']:.3f}")
    tokens = set(re.findall(r"-?\d+\.\d{3}\b", flat))
    clash = vals & tokens
    grade_wise = {f"{blk['summary'][t]['R2']['mean']:.3f}" for p in ("grade_6fold",) for blk in s["protocols"][p]["results"].values() for t in blk["summary"]}
    assert not (clash - grade_wise), sorted(clash - grade_wise)               # (a clash is only tolerated if it is also a grade-wise value)


def test_pdf_replacement_keeps_the_generated_data_disclosure_and_limitations():
    flat = _flat(CLEAN_PDF).lower()
    assert "generated (simulated)" in flat and "external or experimental validation" in flat
    assert "not externally validated" in flat and "limitations" in flat
    assert "thermal conductivity is experimental and unreliable" in flat
    assert "no model is established as statistically best" in flat
    assert "ceramic hardness values are on a different scale" in flat
    assert "single run has no run-to-run range" in flat


def test_pdf_replacement_numbers_equal_the_stored_summary():
    s = json.load(open(ROOT / "outputs" / "v2_validation" / "validation_summary.json"))
    flat = _flat(CLEAN_PDF)
    g = s["protocols"]["grade_6fold"]["results"]
    for fam in ("GradientBoosting", "RandomForest"):
        for t in ("Tensile_Strength_MPa", "Yield_Strength_MPa"):
            r = g[fam]["summary"][t]["R2"]["mean"]
            assert f"{r:.2f}" in flat
    import hashlib as h
    assert h.sha256((ROOT / "outputs" / "v2_validation" / "validation_summary.json").read_bytes()).hexdigest() in flat
    assert s["env"]["dataset_sha256"][:16] in flat
    runs = {len(b["seeds"]) for b in g.values()}
    assert runs == {5, 2}                                                    # the Runs column reflects 5 (original) / 2 (tuned)


def test_pdf_replacement_is_the_output_of_its_generator():
    import make_clean_report as mr
    with tempfile.TemporaryDirectory() as d:
        out = mr.main(out=Path(d) / "r.pdf")
        assert [p.name for p in Path(d).iterdir()] == ["r.pdf"]
        assert _flat(out) == _flat(CLEAN_PDF)                                # shipped PDF == regenerated text
    src = (ROOT / "src" / "make_clean_report.py").read_text()
    assert "joblib" not in src and "cross_val" not in src and ".fit(" not in src


# =============================================================================== nothing else was lost / touched
def test_keep_all_seven_tabs_render_without_exception_in_every_view():
    for name, s in cov._scenarios().items():
        assert not s["exc"], (name, s["exc"])
        assert s["tabs"] == cov.EXPECTED_TABS, name
    s = cov._scenarios()["initial"]
    assert any("Model Performance: grade-wise" in x for x in s["subheaders"])
    assert rel.GENERATED_METRICS_WARNING in s["warnings"] and rel.LIMITATIONS_MD in s["markdown"]


def test_keep_protected_original_figures_and_pdfs_are_byte_identical_to_the_accepted_baseline():
    for f, h in PROTECTED.items():
        assert _sha(ROOT / f) == h, f
    for p in list(ORIG_PDFS.values()) + [HISTORICAL_PDF]:
        assert p.exists()


def test_keep_replacement_assets_are_new_files_under_outputs_phase2a():
    for p in (CLEAN_FIG, CLEAN_PDF):
        assert p.parent == ROOT / "outputs" / "phase2a" and p.exists()
        assert _rel(p) not in PROTECTED


# =============================================================================== final cleanup: historical PDF
def test_final_historical_pdf_is_not_offered_by_any_dashboard_view():
    a = _observed_assets()
    assert len(a["downloads"]) >= 1
    for label, name, fname in a["downloads"]:
        assert not (name and Path(name).name == "Material_Selection_Report.pdf"), (label, name)
        assert "ORIGINAL" not in (label or "") and "historical" not in (label or "").lower(), label
        assert "random_split" not in (fname or ""), fname
    src = (ROOT / "app.py").read_text()
    assert "Material_Selection_Report.pdf" not in src and "Historical report" not in src
    s = cov._scenarios()["initial"]
    assert not any("Historical report" in l for l in s["expanders"]) and "Download ORIGINAL (historical) PDF" not in s["downloads"]


def test_final_clean_replacement_pdf_remains_downloadable_and_is_the_only_download():
    a = _observed_assets()
    offered = {_rel(n) for _, n, _ in a["downloads"] if n}
    assert offered == {"outputs/phase2a/Material_Selection_Report_Grouped_Validation.pdf"}
    assert any(l == rel.PDF_CURRENT_BUTTON for l, _, _ in a["downloads"])
    assert _sha(CLEAN_PDF) == "d79975e01d38b01f438a8cdcf625be14c944c4c310f717ce4357b768d2d0eed1"
    assert _sha(CLEAN_FIG) == "2a965336a68633707987899b390dab08e173aba962489006e879c40e61d0fbe2"


def test_final_historical_pdf_is_preserved_and_byte_identical_to_the_accepted_starting_project():
    assert HISTORICAL_PDF.exists() and HISTORICAL_PDF.parent == ROOT / "outputs"
    assert _sha(HISTORICAL_PDF) == "9e74cf8a0eb04657b8403606d46823eb359bec110a102f1b83aa876a3fd38e8b"


if __name__ == "__main__":
    import traceback
    fails = 0
    for name, fn in sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)):
        try:
            fn(); print("PASS", name)
        except Exception:
            fails += 1; print("FAIL", name); traceback.print_exc()
    print(f"\n{'ALL PASSED' if not fails else str(fails) + ' FAILED'}"); sys.exit(1 if fails else 0)
