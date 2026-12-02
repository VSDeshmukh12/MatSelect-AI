"""
Day 3 - automated dataset-quality tests for data/materials_dataset.csv.

Run from anywhere:
    python tests/test_dataset_quality.py [--json OUT.json]    (plain runner; no pytest needed)
    python -m pytest tests/test_dataset_quality.py -v         (also works if pytest is installed)

READ-ONLY: nothing here writes to data/, models/, outputs/ or the dataset. The baseline dataset is
frozen (SHA-256 pinned below). Mutation self-tests corrupt IN-MEMORY copies only.

Three outcome classes (see docs/DAY3_REPORT.md):
  * FAIL    - integrity failure or an UNEXPECTED change (schema, nulls, IDs, hash, drift from the
              documented anomaly counts, a strict plausibility rule that held on Day 2 and no longer does).
  * WARN    - a DOCUMENTED anomaly (known issues K2-K5, docs errata). Emitted as DocumentedAnomalyWarning.
              Warnings never fail the run, but the exact counts are pinned: if they drift, the test FAILS.
  * PASS    - check satisfied.

Pinned expectations were measured from the frozen dataset on Day 3 and are cross-checked against the Day 2
documentation (docs/*.csv). They are NOT externally sourced values: the dataset is synthetic (known issue K1).
"""
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "materials_dataset.csv"
DOCS = ROOT / "docs"

BASELINE_SHA256 = "44fd3670bbd16e609fdb74febe9cfb23ac5bd891d51b2ea57cb3ee8bb14eda25"


class DocumentedAnomalyWarning(UserWarning):
    """A known, documented data/documentation anomaly (not an unexpected failure)."""


def _documented(code, msg):
    warnings.warn(f"[{code}] {msg}", DocumentedAnomalyWarning, stacklevel=2)


# ------------------------------------------------------------------------------------------------ pinned facts
COLUMNS = [
    "Material_ID", "Material_Name", "Material_Category", "Density_g_cm3", "Tensile_Strength_MPa",
    "Yield_Strength_MPa", "Elastic_Modulus_GPa", "Hardness_HB", "Fatigue_Strength_MPa",
    "Thermal_Conductivity_W_mK", "Melting_Point_C", "Max_Service_Temp_C", "Cost_USD_per_kg",
    "Corrosion_Resistance", "Machinability_Index_1to10", "Sustainability_Score_0to100",
    "Recyclability", "Recommended_Application",
]
TEXT_COLS = ["Material_ID", "Material_Name", "Material_Category", "Corrosion_Resistance", "Recyclability",
             "Recommended_Application"]
NUM_COLS = [c for c in COLUMNS if c not in TEXT_COLS]

CATEGORIES = {"Alloy", "Ceramic", "Composite", "Ferrous Metal", "Non-Ferrous Metal", "Polymer"}
CORROSION = {"Low", "Medium", "High"}
RECYCLABILITY = {"Yes", "Partial", "No"}
CATEGORY_ROWS = {"Alloy": 221, "Polymer": 218, "Ferrous Metal": 168, "Non-Ferrous Metal": 144, "Ceramic": 130,
                 "Composite": 119}

# grade -> (category, corrosion, recyclability, rows)
GRADES = {
    "Alumina Ceramic (Al2O3)": ("Ceramic", "High", "No", 41),
    "Aluminum 6061": ("Non-Ferrous Metal", "High", "Yes", 31),
    "Aluminum 7075": ("Non-Ferrous Metal", "Medium", "Yes", 41),
    "Aluminum Metal Matrix Composite": ("Composite", "Medium", "Partial", 37),
    "Brass": ("Alloy", "High", "Yes", 44),
    "Carbon Fiber Reinforced Polymer (CFRP)": ("Composite", "High", "No", 41),
    "Cast Iron": ("Ferrous Metal", "Low", "Yes", 45),
    "Copper": ("Non-Ferrous Metal", "Medium", "Yes", 32),
    "Glass Fiber Reinforced Polymer (GFRP)": ("Composite", "High", "No", 41),
    "High Carbon Steel": ("Ferrous Metal", "Low", "Yes", 43),
    "Low Carbon Steel": ("Ferrous Metal", "Low", "Yes", 42),
    "Magnesium AZ31": ("Non-Ferrous Metal", "Low", "Yes", 40),
    "Medium Carbon Steel": ("Ferrous Metal", "Low", "Yes", 38),
    "Nickel Alloy Inconel 625": ("Alloy", "High", "Partial", 46),
    "Nylon 6/6": ("Polymer", "High", "Partial", 42),
    "PTFE (Teflon)": ("Polymer", "High", "No", 36),
    "Polycarbonate": ("Polymer", "High", "Partial", 39),
    "Polyethylene HDPE": ("Polymer", "High", "Yes", 54),
    "Polypropylene": ("Polymer", "High", "Yes", 47),
    "Silicon Carbide (SiC)": ("Ceramic", "High", "No", 42),
    "Stainless Steel 304": ("Alloy", "High", "Yes", 35),
    "Stainless Steel 316": ("Alloy", "High", "Yes", 46),
    "Titanium Ti-6Al-4V": ("Alloy", "High", "Partial", 50),
    "Zirconia Ceramic (ZrO2)": ("Ceramic", "High", "No", 47),
}

# global observed bounds / precision / bound-hit counts / grade-explained variance (eta^2)
NUMERIC_BOUNDS = {
    "Density_g_cm3": dict(min=0.9, max=8.959, decimals=3, at_min=1, at_max=1, eta2=0.9997),
    "Tensile_Strength_MPa": dict(min=20.3, max=1499.0, decimals=1, at_min=1, at_max=1, eta2=0.9615),
    "Yield_Strength_MPa": dict(min=10.0, max=1247.4, decimals=1, at_min=1, at_max=1, eta2=0.9496),
    "Elastic_Modulus_GPa": dict(min=0.4, max=444.4, decimals=1, at_min=9, at_max=1, eta2=0.9937),
    "Hardness_HB": dict(min=41.1, max=2797.4, decimals=1, at_min=1, at_max=1, eta2=0.9966),
    "Fatigue_Strength_MPa": dict(min=5.1, max=587.6, decimals=1, at_min=1, at_max=1, eta2=0.9590),
    "Thermal_Conductivity_W_mK": dict(min=0.1, max=399.04, decimals=2, at_min=1, at_max=1, eta2=0.9954),
    "Melting_Point_C": dict(min=120.5, max=2799.6, decimals=1, at_min=1, at_max=1, eta2=0.9992),
    "Max_Service_Temp_C": dict(min=70.4, max=2288.6, decimals=1, at_min=1, at_max=1, eta2=0.9966),
    "Cost_USD_per_kg": dict(min=0.43, max=59.92, decimals=2, at_min=2, at_max=1, eta2=0.9542),
    "Machinability_Index_1to10": dict(min=1.0, max=10.0, decimals=1, at_min=7, at_max=8, eta2=0.9438),
    "Sustainability_Score_0to100": dict(min=20.0, max=85.0, decimals=1, at_min=1, at_max=1, eta2=0.7918),
}
# domain bounds implied by the column NAMES (1to10, 0to100) - integrity, not plausibility
DOMAIN_BOUNDS = {"Machinability_Index_1to10": (1.0, 10.0), "Sustainability_Score_0to100": (0.0, 100.0)}
# generic physical hard limits (NOT source data): anything outside is impossible for any engineering material
PHYSICAL_LIMITS = {
    "Density_g_cm3": (0.1, 22.7), "Elastic_Modulus_GPa": (0.001, 1250.0), "Thermal_Conductivity_W_mK": (0.01, 2500.0),
    "Melting_Point_C": (-50.0, 4000.0), "Max_Service_Temp_C": (-100.0, 4000.0), "Cost_USD_per_kg": (0.0, 1.0e5),
}
ID_RE = re.compile(r"^MAT\d{4}$")
PLAIN_DECIMAL_RE = re.compile(r"^\d+(\.\d+)?$")
NULL_TOKENS = {"", "nan", "na", "n/a", "null", "none", "-", "?", "inf", "-inf"}

CERAMICS = ["Alumina Ceramic (Al2O3)", "Silicon Carbide (SiC)", "Zirconia Ceramic (ZrO2)"]
YIELD_QUESTIONABLE = ["Cast Iron", "Aluminum Metal Matrix Composite", "Carbon Fiber Reinforced Polymer (CFRP)",
                      "Glass Fiber Reinforced Polymer (GFRP)"]

# DOCUMENTED anomalies (known issues K2-K6): exact counts. Drift in any of these is an UNEXPECTED change -> FAIL.
EXPECTED_ANOMALIES = {
    "fatigue_gt_yield_by_grade": {"Brass": 2, "Cast Iron": 2, "Copper": 3, "High Carbon Steel": 2,
                                  "Low Carbon Steel": 1, "Medium Carbon Steel": 5, "Stainless Steel 304": 16,
                                  "Stainless Steel 316": 18},
    "hardness_gt_650_by_category": {"Ceramic": 130},
    "yield_eq_uts_ids": ["MAT0689", "MAT0768"],
    "yield_ge_099_uts_rows": 24,
    "ceramic_rows_with_yield": 130,
    "yield_questionable_rows": 164,
    "polycarbonate_melting_band": (147.3, 155.0),
}
# Day 2 documentation errata discovered by the Day 3 tests (docs left untouched on purpose)
DOCS_ERRATA = {
    "E1": dict(file="docs/DATA_DICTIONARY.md", wrong="55 distinct values", truth="58 distinct Recommended_Application values"),
    "E2": dict(file="docs/known_issues_register.csv", wrong="147.0-155.0",
               truth="K5 prose gives rounded melting bands; actual PC 147.3-155.0, CFRP 304.5-399.5, GFRP 250.9-349.8, SiC 2701.6-2799.6"),
    "E3": dict(file="docs/PROVENANCE_REGISTER.md", wrong="95.0-100%",
               truth="grade explains 94.4% (Machinability) to 100% of variance for non-Sustainability columns; Yield is 94.96%"),
}


# ------------------------------------------------------------------------------------------------ loading
def _read_bytes():
    return DATA.read_bytes()


def parse(raw):
    """raw CSV bytes -> (typed DataFrame, all-strings DataFrame without NA conversion)."""
    return (pd.read_csv(io.BytesIO(raw)),
            pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False))


_CACHE = {}


def load():
    if "d" not in _CACHE:
        raw = _read_bytes()
        _CACHE["d"] = (raw,) + parse(raw)
    return _CACHE["d"]


def _roundtrip(df):
    """mutated in-memory DataFrame -> (df, sdf) as if it had been written and re-read (nothing is written to disk)."""
    return parse(df.to_csv(index=False).encode("utf-8"))


def _docs_csv(name):
    with open(DOCS / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


_DOC_RANGES = {}


def doc_ranges():
    if not _DOC_RANGES:
        for r in _docs_csv("grade_property_ranges.csv"):
            _DOC_RANGES[(r["grade"], r["column"])] = {k: float(r[k]) for k in ("n", "min", "max", "mean", "std")}
    return _DOC_RANGES


# ------------------------------------------------------------------------------------------------ validators
# Each returns a list of problem strings (empty = OK). They take (df, sdf) so the mutation self-tests can reuse them.
def v_shape(df, sdf):
    return [] if df.shape == (1000, 18) else [f"shape {df.shape} != (1000, 18)"]


def v_schema(df, sdf):
    p = []
    if list(df.columns) != COLUMNS:
        p.append(f"columns differ from the documented 18 (order matters): {list(df.columns)}")
        return p
    for c in NUM_COLS:
        if not pd.api.types.is_float_dtype(df[c]):
            p.append(f"{c}: dtype {df[c].dtype} is not float")
    for c in TEXT_COLS:
        if not (pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object):
            p.append(f"{c}: dtype {df[c].dtype} is not text")
    return p


def v_nulls(df, sdf):
    p = [f"{c}: {n} null(s)" for c, n in df.isna().sum().items() if n]
    for c in sdf.columns:
        bad = sdf[c].str.strip().str.lower().isin(NULL_TOKENS)
        if bad.any():
            p.append(f"{c}: {int(bad.sum())} empty/placeholder cell(s), e.g. row {int(bad.idxmax())}")
    return p


def v_whitespace(df, sdf):
    p = [f"header {c!r} has surrounding whitespace" for c in sdf.columns if c != c.strip()]
    for c in TEXT_COLS:
        if c in sdf and (sdf[c] != sdf[c].str.strip()).any():
            p.append(f"{c}: leading/trailing whitespace in {(sdf[c] != sdf[c].str.strip()).sum()} cell(s)")
    return p


def v_duplicates(df, sdf):
    p = []
    if df.Material_ID.duplicated().any():
        p.append(f"{int(df.Material_ID.duplicated().sum())} duplicate Material_ID")
    rest = [c for c in df.columns if c != "Material_ID"]
    if df.duplicated(subset=rest).any():
        p.append(f"{int(df.duplicated(subset=rest).sum())} duplicate row(s) ignoring Material_ID")
    if df.duplicated().any():
        p.append(f"{int(df.duplicated().sum())} fully duplicated row(s)")
    return p


def v_ids(df, sdf):
    ids = sdf.Material_ID
    p = []
    badfmt = ~ids.str.match(ID_RE)
    if badfmt.any():
        p.append(f"{int(badfmt.sum())} Material_ID not matching MAT####, e.g. {ids[badfmt].iloc[0]!r}")
    expected = [f"MAT{i:04d}" for i in range(1, 1001)]          # absolute: the documented baseline is MAT0001..MAT1000
    if list(ids) != expected:
        p.append("Material_ID is not exactly the sequential MAT0001..MAT1000 in file order")
    return p


def v_finite(df, sdf):
    p = []
    for c in NUM_COLS:
        if c not in df:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if not np.isfinite(s.to_numpy(dtype=float)).all():
            p.append(f"{c}: non-finite value(s)")
        elif (s <= 0).any():
            p.append(f"{c}: {int((s <= 0).sum())} non-positive value(s)")
        bad = ~sdf[c].str.match(PLAIN_DECIMAL_RE)
        if bad.any():
            p.append(f"{c}: {int(bad.sum())} cell(s) not plain decimals, e.g. {sdf[c][bad].iloc[0]!r}")
    return p


def v_categories(df, sdf):
    p = []
    if set(df.Material_Category) != CATEGORIES:
        p.append(f"Material_Category values {sorted(set(df.Material_Category))} != documented 6")
    if not set(df.Corrosion_Resistance) <= CORROSION or set(df.Corrosion_Resistance) != CORROSION:
        p.append(f"Corrosion_Resistance values {sorted(set(df.Corrosion_Resistance))}")
    if set(df.Recyclability) != RECYCLABILITY:
        p.append(f"Recyclability values {sorted(set(df.Recyclability))}")
    for c in ("Material_Category", "Corrosion_Resistance", "Recyclability"):
        bad = df.groupby("Material_Name")[c].nunique()
        bad = bad[bad > 1]
        if len(bad):
            p.append(f"{c} not constant within grade: {list(bad.index)}")
    for gname, (cat, cor, rec, _) in GRADES.items():
        x = df[df.Material_Name == gname]
        if len(x) and (set(x.Material_Category) != {cat} or set(x.Corrosion_Resistance) != {cor}
                       or set(x.Recyclability) != {rec}):
            p.append(f"{gname}: labels differ from documented ({cat}/{cor}/{rec})")
    return p


def v_grades(df, sdf):
    p = []
    names = set(df.Material_Name)
    if names != set(GRADES):
        p.append(f"grade set differs: extra {sorted(names - set(GRADES))}, missing {sorted(set(GRADES) - names)}")
    counts = df.Material_Name.value_counts().to_dict()
    for gname, (_, _, _, n) in GRADES.items():
        if counts.get(gname, 0) != n:
            p.append(f"{gname}: {counts.get(gname, 0)} rows != documented {n}")
    if df.Material_Category.value_counts().to_dict() != CATEGORY_ROWS:
        p.append("rows per category differ from documented")
    return p


def v_ranges(df, sdf):
    """global bounds, precision, bound-hit counts + documented per-grade bands (docs/grade_property_ranges.csv)."""
    p = []
    for c, b in NUMERIC_BOUNDS.items():
        if c not in df:
            continue
        s = df[c]
        if not (math.isclose(s.min(), b["min"], abs_tol=1e-9) and math.isclose(s.max(), b["max"], abs_tol=1e-9)):
            p.append(f"{c}: range {s.min()}..{s.max()} != documented {b['min']}..{b['max']}")
        dec = int(sdf[c].str.split(".").str[1].fillna("").str.len().max())
        if dec != b["decimals"]:
            p.append(f"{c}: {dec} decimals != documented {b['decimals']}")
        if (int((s == b["min"]).sum()), int((s == b["max"]).sum())) != (b["at_min"], b["at_max"]):
            p.append(f"{c}: rows at min/max differ from documented")
    for c, (lo, hi) in DOMAIN_BOUNDS.items():
        if c in df and not df[c].between(lo, hi).all():
            p.append(f"{c}: value outside the {lo}-{hi} domain implied by the column name")
    dr = doc_ranges()
    for (gname, c), r in dr.items():
        x = df.loc[df.Material_Name == gname, c] if c in df else pd.Series(dtype=float)
        if len(x) != r["n"]:
            p.append(f"{gname}/{c}: n={len(x)} != documented {int(r['n'])}")
        elif abs(x.min() - r["min"]) > 1e-3 or abs(x.max() - r["max"]) > 1e-3:
            p.append(f"{gname}/{c}: band {x.min()}..{x.max()} != documented {r['min']}..{r['max']}")
    return p


def v_strict_plausibility(df, sdf):
    """Plausibility rules that hold for EVERY row of the frozen dataset (0 violations documented on Days 1-2).
    A violation here is a NEW, unexpected problem -> failure (not a documented anomaly)."""
    p = []
    n = int((df.Yield_Strength_MPa > df.Tensile_Strength_MPa).sum())
    if n:
        p.append(f"{n} row(s) with yield > tensile")
    n = int((df.Fatigue_Strength_MPa > df.Tensile_Strength_MPa).sum())
    if n:
        p.append(f"{n} row(s) with fatigue > tensile")
    n = int((df.Max_Service_Temp_C >= df.Melting_Point_C).sum())
    if n:
        p.append(f"{n} row(s) with max service temperature >= melting point")
    for c, (lo, hi) in PHYSICAL_LIMITS.items():
        bad = ~df[c].between(lo, hi)
        if bad.any():
            p.append(f"{c}: {int(bad.sum())} value(s) outside generic physical limits {lo}..{hi}")
    for c in ("Tensile_Strength_MPa", "Yield_Strength_MPa", "Fatigue_Strength_MPa", "Hardness_HB"):
        if (df[c] <= 0).any():
            p.append(f"{c}: non-positive")
    return p


def anomalies(df):
    """Measure the DOCUMENTED anomalies (K2-K6) in a frame."""
    fy = df[df.Fatigue_Strength_MPa > df.Yield_Strength_MPa].groupby("Material_Name").size().to_dict()
    hb = df[df.Hardness_HB > 650].groupby("Material_Category").size().to_dict()
    ratio = df.Yield_Strength_MPa / df.Tensile_Strength_MPa
    pc = df[df.Material_Name == "Polycarbonate"].Melting_Point_C
    return {
        "fatigue_gt_yield_by_grade": {k: int(v) for k, v in fy.items()},
        "hardness_gt_650_by_category": {k: int(v) for k, v in hb.items()},
        "yield_eq_uts_ids": sorted(df.loc[df.Yield_Strength_MPa == df.Tensile_Strength_MPa, "Material_ID"]),
        "yield_ge_099_uts_rows": int((ratio >= 0.99).sum()),
        "ceramic_rows_with_yield": int(((df.Material_Category == "Ceramic") & df.Yield_Strength_MPa.notna()).sum()),
        "yield_questionable_rows": int(df.Material_Name.isin(YIELD_QUESTIONABLE).sum()),
        "polycarbonate_melting_band": (round(float(pc.min()), 1), round(float(pc.max()), 1)) if len(pc) else None,
    }


def v_anomaly_drift(df, sdf):
    got = anomalies(df)
    return [f"documented anomaly '{k}' changed: expected {EXPECTED_ANOMALIES[k]}, got {got[k]}"
            for k in EXPECTED_ANOMALIES if got[k] != EXPECTED_ANOMALIES[k]]


VALIDATORS = {
    "shape": v_shape, "schema": v_schema, "nulls": v_nulls, "whitespace": v_whitespace,
    "duplicates": v_duplicates, "ids": v_ids, "finite": v_finite, "categories": v_categories,
    "grades": v_grades, "ranges": v_ranges, "strict_plausibility": v_strict_plausibility,
    "anomaly_drift": v_anomaly_drift,
}


def _assert_clean(name):
    raw, df, sdf = load()
    probs = VALIDATORS[name](df, sdf)
    assert not probs, f"{name}: " + "; ".join(probs[:8])


# ================================================================================================ INTEGRITY (FAIL on any problem)
def test_integrity_baseline_sha256():
    raw, df, sdf = load()
    got = hashlib.sha256(raw).hexdigest()
    assert got == BASELINE_SHA256, f"dataset SHA-256 {got} != baseline {BASELINE_SHA256}"


def test_integrity_hash_agrees_with_project_records():
    """The pinned hash must agree with the Phase 1 manifest and the Day 2 documents (three independent records)."""
    m = (ROOT / "outputs" / "grouped_validation" / "PHASE1_SHA256_MANIFEST.txt").read_text()
    line = [ln for ln in m.splitlines() if ln.strip().endswith("data/materials_dataset.csv")]
    assert line and line[0].split()[0] == BASELINE_SHA256, "Phase 1 manifest hash differs"
    for f in ("DATA_DICTIONARY.md", "PROVENANCE_REGISTER.md"):
        assert BASELINE_SHA256 in (DOCS / f).read_text(encoding="utf-8"), f"{f} does not record the baseline hash"


def test_integrity_file_format():
    raw, df, sdf = load()
    assert not raw.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM present"
    text = raw.decode("utf-8")
    rows = list(csv.reader(io.StringIO(text)))
    assert len(rows) == 1001, f"{len(rows)} CSV records (expected header + 1000)"
    assert {len(r) for r in rows} == {18}, "inconsistent field count"
    assert rows[0] == COLUMNS


def test_integrity_shape_1000x18():
    _assert_clean("shape")


def test_integrity_schema_columns_and_dtypes():
    _assert_clean("schema")


def test_integrity_no_nulls_or_placeholders():
    _assert_clean("nulls")


def test_integrity_no_whitespace_problems():
    _assert_clean("whitespace")


def test_integrity_no_duplicates():
    _assert_clean("duplicates")


def test_integrity_ids_unique_formatted_sequential():
    _assert_clean("ids")


def test_integrity_numeric_values_finite_positive_plain_decimals():
    _assert_clean("finite")


def test_integrity_categories_and_label_constancy():
    _assert_clean("categories")


def test_integrity_24_grades_and_row_counts():
    raw, df, sdf = load()
    _assert_clean("grades")
    assert df.Material_Name.nunique() == 24 and len(GRADES) == 24
    assert sum(v[3] for v in GRADES.values()) == 1000
    counts = df.Material_Name.value_counts()
    assert counts.min() == 31 and counts.max() == 54


def test_integrity_documented_ranges_global_and_per_grade():
    _assert_clean("ranges")


def test_integrity_paths_independent_of_cwd():
    old = os.getcwd()
    try:
        os.chdir(os.path.abspath(os.sep))
        _CACHE.clear()
        raw, df, sdf = load()
        assert df.shape == (1000, 18)
    finally:
        os.chdir(old)
        _CACHE.clear()


# ================================================================================================ DOCS CONSISTENCY
def test_docs_known_issues_register_k1_to_k9():
    rows = _docs_csv("known_issues_register.csv")
    assert [r["issue_id"] for r in rows] == [f"K{i}" for i in range(1, 10)]
    assert all(r["status"] == "Documented; data not modified" for r in rows)
    sev = {r["issue_id"]: r["severity"] for r in rows}
    assert sev == {"K1": "Critical", "K2": "High", "K3": "High", "K4": "Medium", "K5": "Medium", "K6": "Info",
                   "K7": "Medium", "K8": "Medium", "K9": "Medium"}, sev
    assert all(r["evidence"].strip() and r["effect"].strip() and r["action"].strip() for r in rows)


def test_docs_data_dictionary_matches_data():
    raw, df, sdf = load()
    rows = _docs_csv("data_dictionary.csv")
    assert [r["column"] for r in rows] == COLUMNS
    for r in rows:
        s = df[r["column"]]
        assert int(r["null_count"]) == int(s.isna().sum()) == 0, r["column"]
        assert int(r["distinct_values"]) == s.nunique(), (r["column"], r["distinct_values"], s.nunique())
        if r["observed_min"]:
            assert math.isclose(float(r["observed_min"]), s.min(), rel_tol=1e-5), r["column"]
            assert math.isclose(float(r["observed_max"]), s.max(), rel_tol=1e-5), r["column"]
            assert int(r["rows_at_min"]) == NUMERIC_BOUNDS[r["column"]]["at_min"], r["column"]
            assert int(r["rows_at_max"]) == NUMERIC_BOUNDS[r["column"]]["at_max"], r["column"]
            assert abs(float(r["eta2_grade_explained_variance"]) - NUMERIC_BOUNDS[r["column"]]["eta2"]) <= 0.0006, r["column"]


def test_docs_grade_register_matches_data():
    raw, df, sdf = load()
    rows = _docs_csv("provenance_register_grades.csv")
    assert {r["grade"] for r in rows} == set(GRADES) and len(rows) == 24
    a = anomalies(df)
    fy = {r["grade"]: int(r["rows_fatigue_gt_yield"]) for r in rows if int(r["rows_fatigue_gt_yield"])}
    assert fy == a["fatigue_gt_yield_by_grade"] == EXPECTED_ANOMALIES["fatigue_gt_yield_by_grade"]
    for r in rows:
        cat, cor, rec, n = GRADES[r["grade"]]
        assert (r["category"], r["corrosion_label"], r["recyclability_label"], int(r["n_rows"])) == (cat, cor, rec, n), r["grade"]
    assert sorted(r["grade"] for r in rows if int(r["rows_yield_equal_uts"])) == ["PTFE (Teflon)", "Polyethylene HDPE"]
    assert sum(int(r["rows_hardness_gt_650"]) for r in rows) == 130


def test_docs_zero_externally_verified_cells():
    rows = _docs_csv("provenance_register_columns.csv")
    assert len(rows) == 18 and all(r["externally_verified_cells"] == "0" for r in rows)
    assert all(r["verification_status"].startswith("Not verified") for r in rows)
    assert "0 of 18,000" in (DOCS / "PROVENANCE_REGISTER.md").read_text(encoding="utf-8")


# ================================================================================================ PLAUSIBILITY
def test_plausibility_strict_rules_hold():
    """yield<=tensile, fatigue<=tensile, service<melting, generic physical limits: no violations (a break is unexpected)."""
    _assert_clean("strict_plausibility")


def test_plausibility_documented_anomalies_unchanged():
    """The documented anomalies must be EXACTLY the documented ones (counts pinned); drift = FAIL, presence = WARN."""
    _assert_clean("anomaly_drift")
    a = anomalies(load()[1])
    _documented("K4", f"fatigue > yield in {sum(a['fatigue_gt_yield_by_grade'].values())} rows "
                      f"({a['fatigue_gt_yield_by_grade']}); documented, not repaired")
    _documented("K3", f"Hardness_HB > 650 (outside valid Brinell) in {sum(a['hardness_gt_650_by_category'].values())} "
                      f"rows, all Ceramic; documented, not repaired")
    _documented("K2", f"yield supplied for {a['ceramic_rows_with_yield']} ceramic rows (brittle) and "
                      f"{a['yield_questionable_rows']} questionable rows; {len(a['yield_eq_uts_ids'])} rows have yield == tensile "
                      f"{a['yield_eq_uts_ids']}; documented, not repaired")
    _documented("K5", f"Polycarbonate Melting_Point_C {a['polycarbonate_melting_band']} looks glass-transition-like; "
                      f"CFRP/GFRP do not melt; documented, not repaired")


# ================================================================================================ KNOWN ISSUES K1-K9
def test_known_issue_K1_synthetic_no_provenance():
    raw, df, sdf = load()
    # no per-value provenance columns
    forbidden = re.compile(r"source|reference|citation|cite|uncertain|provenance|verified|unit", re.I)
    assert not [c for c in df.columns if forbidden.search(c)], "dataset gained provenance-like columns - update docs/registers"
    # grade identity dominates every numeric column (the 'effectively 24 points' finding); Sustainability is the exception
    g = df.groupby("Material_Name")
    for c, b in NUMERIC_BOUNDS.items():
        grand = df[c].mean()
        eta2 = ((g[c].transform("mean") - grand) ** 2).sum() / ((df[c] - grand) ** 2).sum()
        assert abs(eta2 - b["eta2"]) <= 0.0006, (c, eta2, b["eta2"])
        if c == "Sustainability_Score_0to100":
            assert 0.78 <= eta2 <= 0.80
        else:
            assert eta2 >= 0.94, (c, eta2)
    # no project file claims Callister (or any single-source) provenance
    for p in [ROOT / "README.md", ROOT / "app.py", DATA] + sorted((ROOT / "src").glob("*.py")):
        assert "callister" not in p.read_text(encoding="utf-8", errors="ignore").lower(), f"{p.name} mentions Callister"
    # 18,000 cells, 0 verified (docs) - and no Callister claim in any Day 2 doc line without a negation
    neg = re.compile(r"\b(not|no|never|none|without)\b", re.I)
    for f in ("DATA_DICTIONARY.md", "PROVENANCE_REGISTER.md"):
        for ln in (DOCS / f).read_text(encoding="utf-8").splitlines():
            if "callister" in ln.lower():
                cells = [c.strip() for c in ln.strip().strip("|").split(" | ")]
                prohibited_cell = len(cells) == 2 and cells[1].startswith('"') and "callister" in cells[1].lower()
                assert neg.search(ln) or prohibited_cell, f"{f}: possible positive Callister claim: {ln[:100]}"


def test_known_issue_K2_yield_for_brittle_grades():
    raw, df, sdf = load()
    cer = df[df.Material_Name.isin(CERAMICS)]
    assert len(cer) == 130 and cer.Yield_Strength_MPa.notna().all()
    r = (cer.Yield_Strength_MPa / cer.Tensile_Strength_MPa).groupby(cer.Material_Name).mean()
    assert 0.85 <= r.min() and r.max() <= 0.93, r.to_dict()
    assert int(df.Material_Name.isin(YIELD_QUESTIONABLE).sum()) == 164
    a = anomalies(df)
    assert a["yield_eq_uts_ids"] == ["MAT0689", "MAT0768"] and a["yield_ge_099_uts_rows"] == 24
    assert (df.Yield_Strength_MPa > df.Tensile_Strength_MPa).sum() == 0


def test_known_issue_K3_hardness_scales_mixed():
    raw, df, sdf = load()
    big = df[df.Hardness_HB > 650]
    assert len(big) == 130 and set(big.Material_Category) == {"Ceramic"}
    band = lambda cat: (float(df[df.Material_Category == cat].Hardness_HB.min()), float(df[df.Material_Category == cat].Hardness_HB.max()))
    assert band("Ceramic") == (1104.5, 2797.4)
    assert band("Polymer") == (51.7, 99.7)
    assert band("Composite") == (80.4, 157.5)
    assert df[df.Material_Category != "Ceramic"].Hardness_HB.max() <= 650
    ss = (df.Hardness_HB - df.Hardness_HB.mean()) ** 2
    share = ss[df.Material_Category == "Ceramic"].sum() / ss.sum()
    assert abs(share - 0.87) < 0.005, share


def test_known_issue_K4_fatigue_gt_yield_and_undefined_conditions():
    raw, df, sdf = load()
    a = anomalies(df)
    assert a["fatigue_gt_yield_by_grade"] == EXPECTED_ANOMALIES["fatigue_gt_yield_by_grade"]
    assert sum(a["fatigue_gt_yield_by_grade"].values()) == 49
    assert (df.Fatigue_Strength_MPa > df.Tensile_Strength_MPa).sum() == 0
    assert not [c for c in df.columns if re.search(r"cycle|ratio|R_?ratio|stress_?ratio", c, re.I)], "fatigue test-condition column appeared"


def test_known_issue_K5_melting_point_meaning_differs_by_class():
    raw, df, sdf = load()
    band = lambda gname: (round(float(df[df.Material_Name == gname].Melting_Point_C.min()), 1),
                          round(float(df[df.Material_Name == gname].Melting_Point_C.max()), 1))
    assert band("Polycarbonate") == (147.3, 155.0)
    assert band("Carbon Fiber Reinforced Polymer (CFRP)") == (304.5, 399.5)
    assert band("Glass Fiber Reinforced Polymer (GFRP)") == (250.9, 349.8)
    assert band("Silicon Carbide (SiC)") == (2701.6, 2799.6)
    assert (df.Max_Service_Temp_C < df.Melting_Point_C).all()
    # crystalline / pure-material single values stay in narrow bands (documented as the 'clean' cases)
    lo, hi = band("Copper")
    assert hi - lo <= 6
    assert df[df.Material_Name.isin(["Polyethylene HDPE", "Polypropylene", "Nylon 6/6", "PTFE (Teflon)"])].Melting_Point_C.max() < 340


def test_known_issue_K6_yield_equals_uts_correction():
    raw, df, sdf = load()
    eq = df[df.Yield_Strength_MPa == df.Tensile_Strength_MPa]
    assert sorted(eq.Material_ID) == ["MAT0689", "MAT0768"]
    assert sorted(eq.Material_Name) == ["PTFE (Teflon)", "Polyethylene HDPE"]
    ci = df[df.Material_Name == "Cast Iron"]
    assert (ci.Yield_Strength_MPa == ci.Tensile_Strength_MPa).sum() == 0
    ratio = ci.Yield_Strength_MPa / ci.Tensile_Strength_MPa
    assert round(float(ratio.max()), 4) == 0.9993 and ci.loc[ratio.idxmax(), "Material_ID"] == "MAT0964"
    # the Day 1 statement ("3 rows ... cast iron") must not reappear in the Day 2/3 documents as a claim
    assert "Cast iron's maximum yield/UTS is 0.9993" in (DOCS / "PROVENANCE_REGISTER.md").read_text(encoding="utf-8")


def test_known_issue_K7_categories_overlap_and_labels_constant():
    raw, df, sdf = load()
    cat = df.groupby("Material_Name").Material_Category.first()
    assert cat["Stainless Steel 304"] == cat["Brass"] == cat["Nickel Alloy Inconel 625"] == cat["Titanium Ti-6Al-4V"] == "Alloy"
    assert {cat[k] for k in ("Low Carbon Steel", "Medium Carbon Steel", "High Carbon Steel", "Cast Iron")} == {"Ferrous Metal"}
    assert {cat[k] for k in ("Aluminum 6061", "Aluminum 7075", "Copper", "Magnesium AZ31")} == {"Non-Ferrous Metal"}
    for c in ("Material_Category", "Corrosion_Resistance", "Recyclability"):
        assert (df.groupby("Material_Name")[c].nunique() == 1).all(), c
    apps = df.groupby("Material_Name").Recommended_Application.nunique()
    assert df.Recommended_Application.nunique() == 58          # NB: Day 2 docs say 55 -> erratum E1
    assert apps.min() == 2 and apps.max() == 4 and round(float(apps.mean()), 1) == 3.0


def test_known_issue_K8_missing_definitions_and_bounded_scores():
    raw, df, sdf = load()
    m, s = df.Machinability_Index_1to10, df.Sustainability_Score_0to100
    assert (int((m == 1.0).sum()), int((m == 10.0).sum())) == (7, 8)
    assert (float(s.min()), float(s.max()), s.nunique()) == (20.0, 85.0, 499)
    # K8 = definitions/units are NOT in the dataset: no price-year, method, environment or measurement-basis columns
    assert not [c for c in df.columns if re.search(r"year|currency|method|environment|temperature_of|basis|direction", c, re.I)]
    reg = {r["issue_id"]: r for r in _docs_csv("known_issues_register.csv")}
    assert "Not stated anywhere" in reg["K8"]["evidence"]


def test_known_issue_K9_condition_temper_standard_absent():
    raw, df, sdf = load()
    assert not [c for c in df.columns if re.search(r"temper|condition|heat|treat|standard|designation|grade_?code|layup", c, re.I)]
    pat = re.compile(r"\bT\d{1,4}\b|-T\d|\bH\d{2}\b|\bannealed\b|\btempered\b|\bquenched\b|\bcold[- ]worked\b|\bASTM\b|\bISO\b|\bEN ?\d|\bIS ?\d|\bUNS\b", re.I)
    assert not [g for g in GRADES if pat.search(g)], "a grade name now carries a temper/standard designation"
    assert len(df.Material_Name.unique()) == 24


# ================================================================================================ DOCS ERRATA (documented, WARN)
def test_docs_errata_tracked():
    """Day 3 found factual slips in the Day 2 prose. They are listed in DOCS_ERRATA and reported as warnings while the
    prose is unchanged; if the docs are later corrected the test passes silently. The DATA truth is asserted exactly."""
    raw, df, sdf = load()
    truth_ok = (df.Recommended_Application.nunique() == 58
                and anomalies(df)["polycarbonate_melting_band"] == (147.3, 155.0))
    assert truth_ok
    dd = (DOCS / "DATA_DICTIONARY.md").read_text(encoding="utf-8")
    ki = (DOCS / "known_issues_register.csv").read_text(encoding="utf-8")
    pr = (DOCS / "PROVENANCE_REGISTER.md").read_text(encoding="utf-8")
    csvd = (DOCS / "data_dictionary.csv").read_text(encoding="utf-8")
    if "55 distinct values" in dd or "55 distinct values" in csvd:
        _documented("E1", "Day 2 docs say Recommended_Application has 55 distinct values; the data has 58 (the same "
                          "data_dictionary.csv distinct_values column already says 58)")
    if "147.0-155.0" in ki or "147.0-155.0" in pr:
        _documented("E2", "Day 2 K5 prose melting bands are rounded (PC 147.0-155.0; actual 147.3-155.0; CFRP/GFRP/SiC similar)")
    if "95.0-100%" in ki or "95.0-100%" in pr:
        _documented("E3", "Day 2 K1 prose '95.0-100% of variance' is not exact: Machinability 94.4%, Yield 94.96% (Sustainability 79%)")


# ================================================================================================ SELF-TESTS (mutation: prove the validators can fail)
def _mutations():
    """(case name, in-memory mutation, validators that MUST report a problem)."""
    def at(df, i, col, val):
        d = df.copy(); d.loc[i, col] = val; return d

    def drop_col(df): return df.drop(columns=["Density_g_cm3"])
    def reorder(df): return df[[COLUMNS[1], COLUMNS[0]] + COLUMNS[2:]]
    def rename(df): return df.rename(columns={"Hardness_HB": "Hardness"})
    def drop_row(df): return df.iloc[:-1].copy()
    def dup_id(df): return at(df, 1, "Material_ID", df.loc[0, "Material_ID"])
    def dup_row(df):
        d = df.copy(); d.loc[1, [c for c in COLUMNS if c != "Material_ID"]] = d.loc[0, [c for c in COLUMNS if c != "Material_ID"]].values; return d
    def swap_ids(df):
        d = df.copy(); d.loc[[0, 1], "Material_ID"] = d.loc[[1, 0], "Material_ID"].values; return d
    def sci_not(df):
        d = df.copy(); d["Density_g_cm3"] = d["Density_g_cm3"].astype(object); d.loc[3, "Density_g_cm3"] = "1e-1"; return d
    def label_flip(df):
        j = df.index[df.Material_Name == "Brass"][0]; return at(df, j, "Recyclability", "No")
    def relabel_grade(df):
        j = df.index[df.Material_Name == "Brass"][0]; return at(df, j, "Material_Name", "Copper")
    def unknown_grade(df): return at(df, 7, "Material_Name", "Unobtainium")
    def al_out_of_band(df):
        j = df.index[df.Material_Name == "Aluminum 6061"][0]; return at(df, j, "Tensile_Strength_MPa", 1400.0)
    def yield_gt_uts(df):
        j = df.index[df.Material_Name == "Low Carbon Steel"][0]
        d = df.copy(); d.loc[j, "Yield_Strength_MPa"] = d.loc[j, "Tensile_Strength_MPa"] + 10; return d
    def service_ge_melt(df):
        j = df.index[df.Material_Name == "Copper"][0]
        d = df.copy(); d.loc[j, "Max_Service_Temp_C"] = d.loc[j, "Melting_Point_C"] + 1; return d
    def new_fatigue_anomaly(df):
        j = df.index[df.Material_Name == "Titanium Ti-6Al-4V"][0]
        d = df.copy(); d.loc[j, "Fatigue_Strength_MPa"] = d.loc[j, "Yield_Strength_MPa"] + 1; return d
    def metal_hardness_700(df):
        j = df.index[df.Material_Name == "Cast Iron"][0]; return at(df, j, "Hardness_HB", 700.0)
    def extra_equal(df):
        j = df.index[df.Material_Name == "Aluminum 7075"][0]
        d = df.copy(); d.loc[j, "Yield_Strength_MPa"] = d.loc[j, "Tensile_Strength_MPa"]; return d

    return [
        ("drop_column", drop_col, ["schema", "shape"]),
        ("reorder_columns", reorder, ["schema"]),
        ("rename_column", rename, ["schema"]),
        ("drop_row", drop_row, ["shape", "ids", "grades"]),
        ("nan_numeric", lambda d: at(d, 5, "Cost_USD_per_kg", np.nan), ["nulls"]),
        ("empty_text", lambda d: at(d, 5, "Recyclability", ""), ["nulls"]),
        ("na_token_text", lambda d: at(d, 5, "Corrosion_Resistance", "N/A"), ["nulls"]),
        ("trailing_space", lambda d: at(d, 5, "Material_Name", d.loc[5, "Material_Name"] + " "), ["whitespace", "grades"]),
        ("duplicate_id", dup_id, ["duplicates", "ids"]),
        ("duplicate_row", dup_row, ["duplicates"]),
        ("bad_id_format", lambda d: at(d, 9, "Material_ID", "MAT01"), ["ids"]),
        ("ids_out_of_order", swap_ids, ["ids"]),
        ("inf_value", lambda d: at(d, 4, "Tensile_Strength_MPa", np.inf), ["finite"]),
        ("negative_value", lambda d: at(d, 4, "Density_g_cm3", -1.0), ["finite", "ranges"]),
        ("zero_value", lambda d: at(d, 4, "Cost_USD_per_kg", 0.0), ["finite"]),
        # pandas parses 1e-1 as float, so only the plain-decimal check can see scientific notation
        ("scientific_notation", sci_not, ["finite"]),
        ("category_typo", lambda d: at(d, 2, "Material_Category", "Ceramics"), ["categories"]),
        ("corrosion_invalid", lambda d: at(d, 2, "Corrosion_Resistance", "Very High"), ["categories"]),
        ("label_inconsistent_in_grade", label_flip, ["categories"]),
        ("grade_relabelled", relabel_grade, ["grades", "categories"]),
        ("unknown_grade", unknown_grade, ["grades"]),
        ("density_out_of_range", lambda d: at(d, 3, "Density_g_cm3", 100.0), ["ranges", "strict_plausibility"]),
        ("outside_grade_band", al_out_of_band, ["ranges"]),
        ("extra_decimal_place", lambda d: at(d, 3, "Tensile_Strength_MPa", 123.456), ["ranges"]),
        ("sustainability_over_100", lambda d: at(d, 3, "Sustainability_Score_0to100", 120.0), ["ranges"]),
        ("strict_yield_gt_uts", yield_gt_uts, ["strict_plausibility", "ranges"]),
        ("strict_service_ge_melting", service_ge_melt, ["strict_plausibility", "ranges"]),
        ("anomaly_drift_new_fatigue_gt_yield", new_fatigue_anomaly, ["anomaly_drift"]),
        ("anomaly_drift_metal_hardness_over_650", metal_hardness_700, ["anomaly_drift"]),
        ("anomaly_drift_new_yield_eq_uts", extra_equal, ["anomaly_drift"]),
    ]


def test_selftest_control_validators_all_clean_on_baseline():
    raw, df, sdf = load()
    assert {n: fn(df, sdf) for n, fn in VALIDATORS.items() if fn(df, sdf)} == {}


def test_selftest_validators_detect_every_injected_fault():
    """Each corruption is applied to an in-memory copy (never to disk); the named validators MUST flag it."""
    raw, df, sdf = load()
    missed = []
    cases = _mutations()
    for name, mutate, must_fire in cases:
        mdf, msdf = _roundtrip(mutate(df.copy()))
        for v in must_fire:
            try:
                probs = VALIDATORS[v](mdf, msdf)
            except Exception as e:  # a validator crashing on corrupt data still counts as 'not clean', but record it
                probs = [f"raised {type(e).__name__}"]
            if not probs:
                missed.append((name, v))
    assert not missed, f"validators failed to detect injected faults: {missed}"
    assert len(cases) >= 25


def test_selftest_hash_check_detects_a_single_changed_byte():
    raw, df, sdf = load()
    mutated = bytearray(raw); mutated[-5] ^= 0x01
    assert hashlib.sha256(bytes(mutated)).hexdigest() != BASELINE_SHA256
    assert hashlib.sha256(raw).hexdigest() == BASELINE_SHA256


def test_selftest_tests_do_not_modify_dataset():
    before = hashlib.sha256(DATA.read_bytes()).hexdigest()
    load()
    _roundtrip(load()[1])
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == before == BASELINE_SHA256


# ================================================================================================ runner
def _category(name):
    for k in ("integrity", "docs", "plausibility", "known_issue", "selftest"):
        if name.startswith(f"test_{k}"):
            return k
    return "other"


def main(argv):
    out_json = argv[argv.index("--json") + 1] if "--json" in argv else None
    results, n_fail = [], 0
    for name, fn in list(globals().items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        _CACHE.clear()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                fn(); status, err = "PASS", ""
            except FileNotFoundError as e:
                # UPGRADE: the code-only package ships without docs/. Checks that read those documents are SKIPPED
                # (reported as such, never counted as passed). If docs/ exists, a missing file is still a FAIL.
                if not DOCS.exists() and str(DOCS) in str(e):
                    status, err = "SKIP", "documentation (docs/) not shipped in this package; check not run"
                else:
                    status, err = "FAIL", f"{type(e).__name__}: {e}"; n_fail += 1
            except Exception as e:  # noqa: BLE001
                status, err = "FAIL", f"{type(e).__name__}: {e}"; n_fail += 1
        doc = [str(x.message) for x in w if issubclass(x.category, DocumentedAnomalyWarning)]
        other = [f"{x.category.__name__}: {x.message}" for x in w if not issubclass(x.category, DocumentedAnomalyWarning)]
        results.append(dict(test=name, group=_category(name), status=status, error=err, documented_warnings=doc, other_warnings=other))
        print(status, name + (f"  -> {err[:300]}" if err else ""))
        for m in doc:
            print("     WARN (documented)", m)
        for m in other:
            print("     NOTE (other warning)", m[:160])
    groups = {}
    for r in results:
        g = groups.setdefault(r["group"], dict(PASS=0, FAIL=0, SKIP=0)); g[r["status"]] += 1
    n_warn = sum(len(r["documented_warnings"]) for r in results)
    print("\nBy group:", {k: v for k, v in groups.items()})
    n_skip = sum(r["status"] == "SKIP" for r in results)
    print(f"SUMMARY: {len(results) - n_fail - n_skip} passed, {n_fail} failed, {n_skip} skipped, {len(results)} tests; "
          f"{n_warn} documented-anomaly warning(s) (not failures)")
    if out_json:
        Path(out_json).write_text(json.dumps(dict(total=len(results), passed=len(results) - n_fail - n_skip, failed=n_fail, skipped=n_skip,
                                                  documented_warnings=n_warn, groups=groups, results=results), indent=1))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
