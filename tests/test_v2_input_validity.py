"""
Tests for src/input_validity.py (the Alloy / category input-range warning fix).
Run from the project root:  python tests/test_v2_input_validity.py      (also works with pytest)
"""
import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import input_validity as iv  # noqa: E402

DF = pd.read_csv(ROOT / "data" / "materials_dataset.csv")
OLD_DEFAULTS = dict(Density_g_cm3=2.7, Melting_Point_C=650, Max_Service_Temp_C=200, Cost_USD_per_kg=3.0,
                    Machinability_Index_1to10=7.0, Sustainability_Score_0to100=60)   # the old slider defaults in app.py


def _old_check(category, values):
    """Verbatim logic of the ORIGINAL app.py warning (category-wide min/max only)."""
    cat = DF[DF["Material_Category"] == category]
    return [c for c, v in values.items() if v < cat[c].min() or v > cat[c].max()]


def test_original_alloy_warning_reproduced():
    """Documents the audit finding: the old default inputs triggered range warnings for Alloy."""
    assert _old_check("Alloy", OLD_DEFAULTS) == ["Density_g_cm3", "Melting_Point_C"]


def test_every_grade_start_point_is_clean():
    """Starting sliders from any real grade yields NO warning (the spurious-warning bug is gone)."""
    for cat in DF["Material_Category"].unique():
        for g in iv.grades_in_category(DF, cat):
            d = iv.grade_defaults(DF, g)
            co, rc = iv.grade_categorical(DF, g)
            chk = iv.check_input(DF, cat, d, co, rc)
            assert chk.level == iv.LEVEL_OBSERVED and g in chk.matching_grades, (g, chk.messages())
            assert chk.messages() == []


def test_old_defaults_still_warn_for_alloy_and_say_why():
    chk = iv.check_input(DF, "Alloy", OLD_DEFAULTS, "High", "Yes")
    assert chk.level == iv.LEVEL_OUTSIDE
    text = " ".join(chk.messages())
    assert "Density" in text and "Melting point" in text and "4.423" in text   # names the feature and the observed range


def test_extrapolation_is_never_silent():
    for cat in DF["Material_Category"].unique():
        sub = DF[DF["Material_Category"] == cat]
        for f in iv.NUMERIC_FEATURES:
            vals = {c: float(sub[c].median()) for c in iv.NUMERIC_FEATURES}
            vals[f] = float(sub[f].max()) * 1.5 + 1.0
            chk = iv.check_input(DF, cat, vals, *iv.grade_categorical(DF, iv.grades_in_category(DF, cat)[0]))
            assert chk.level == iv.LEVEL_OUTSIDE and chk.messages(), (cat, f)


def test_unobserved_categorical_combination_flagged():
    d = iv.grade_defaults(DF, "Brass")
    chk = iv.check_input(DF, "Alloy", d, "Low", "Yes")   # Alloy + Low corrosion never occurs
    assert not chk.categorical_combo_seen and chk.messages()
    assert "never been observed" in " ".join(chk.messages())
    chk_ok = iv.check_input(DF, "Alloy", d, "High", "Yes")
    assert chk_ok.categorical_combo_seen


def test_between_grades_inside_category_box_is_warned():
    """Inside the category min/max box (old check: silent) but inside no single grade -> level 1 warning."""
    vals = dict(Density_g_cm3=6.0, Melting_Point_C=1300, Max_Service_Temp_C=1000, Cost_USD_per_kg=20.0,
                Machinability_Index_1to10=5.0, Sustainability_Score_0to100=50)
    assert _old_check("Alloy", vals) == []                     # the old check said nothing
    chk = iv.check_input(DF, "Alloy", vals, "High", "Yes")
    assert chk.level == iv.LEVEL_UNOBSERVED and chk.matching_grades == [] and chk.messages()


def test_defaults_respect_slider_bounds():
    for g in DF["Material_Name"].unique():
        d = iv.grade_defaults(DF, g)
        for f, v in d.items():
            assert DF[f].min() - 1e-9 <= v <= DF[f].max() + 1e-9, (g, f, v)


def test_dataset_unchanged_by_checker():
    import hashlib
    h = hashlib.sha256((ROOT / "data" / "materials_dataset.csv").read_bytes()).hexdigest()
    assert h == "44fd3670bbd16e609fdb74febe9cfb23ac5bd891d51b2ea57cb3ee8bb14eda25"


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
