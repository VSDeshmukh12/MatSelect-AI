"""
Tests for the approved grade-level ranking specification (src/grade_ranking.py, src/grade_ranking_labels.py).

Run from the project root:  python tests/test_grade_ranking.py      (also works with pytest)

Groups:
  test_feas_*      feasibility shares, statuses, exact thresholds, tied limiting requirements, empty pool
  test_valid_*     input validation
  test_matrix_* / test_rank_*   decision matrix, hand-calculated closeness, ties, n/a closeness, row-count invariance
  test_real_*      pinned results on the canonical dataset (read-only)
  test_fix_*       Phase 1B corrections: limiting-requirement shares, empty-pool / tied-closest message
  test_fix_* (final) rank footnote, rank conventions, exact percent formatting of the partial threshold
  test_resample_*  dataset-resampling sensitivity: determinism, independent re-implementation, tie handling, fixed pool
  test_labels_*    wording restrictions and approved label text
  test_legacy_*    the specimen-level engine is unchanged
"""
import copy
import hashlib
import json
import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import grade_ranking as G  # noqa: E402
import grade_ranking_labels as L  # noqa: E402
from application_profiles import (APPLICATION_PROFILES, BENEFIT_FLAGS, CRITERIA,  # noqa: E402
                                  get_profile_weights)
from recommend import recommend_materials_ahp_topsis  # noqa: E402

DF = pd.read_csv(ROOT / "data" / "materials_dataset.csv")
W_GE, _ = get_profile_weights("General Engineering")
W_EQ = {c: 1.0 / len(CRITERIA) for c in CRITERIA}
KW_REAL = dict(min_tensile=300, min_yield=200, max_density=5.0, max_cost=15.0)


# ----------------------------------------------------------------------------- helpers
def make_df(grades, category="Cat"):
    """grades: {name: [record overrides]} -> DataFrame with every column the ranking needs."""
    rows, i = [], 0
    for g, recs in grades.items():
        for r in recs:
            row = {c: 10.0 for c in CRITERIA}
            row.update(Max_Service_Temp_C=500.0, Material_Name=g, Material_Category=category,
                       Material_ID=f"R{i:05d}")
            row.update(r)
            rows.append(row)
            i += 1
    return pd.DataFrame(rows)


def tensile_recs(n_pass, n, pass_val=400.0, fail_val=100.0):
    return [{"Tensile_Strength_MPa": pass_val}] * n_pass + [{"Tensile_Strength_MPa": fail_val}] * (n - n_pass)


CONS5 = dict(min_tensile=300, min_yield=300, max_cost=20, max_density=8, min_temp_capability=400)


def counts_grade(n=10, tensile=10, yld=10, cost=10, dens=10, temp=10):
    """n records; requirement k is met by the first k_count records only."""
    out = []
    for i in range(n):
        out.append({"Tensile_Strength_MPa": 500.0 if i < tensile else 100.0,
                    "Yield_Strength_MPa": 500.0 if i < yld else 100.0,
                    "Cost_USD_per_kg": 10.0 if i < cost else 50.0,
                    "Density_g_cm3": 5.0 if i < dens else 12.0,
                    "Max_Service_Temp_C": 500.0 if i < temp else 100.0})
    return out


def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"expected {exc.__name__}, got {type(e).__name__}: {e}")
    raise AssertionError(f"expected {exc.__name__}, nothing raised")


def _tied_closest_df():
    """No grade reaches 50%; P (3 of 10, limiting = tensile) and R (6 of 20, limiting = cost) tie at 30%; Q is lower."""
    return make_df({"P": counts_grade(tensile=3),
                    "R": counts_grade(n=20, cost=6),
                    "Q": counts_grade(tensile=2)})


def only(weights_on):
    return {c: (1.0 if c in weights_on else 0.0) for c in CRITERIA}


# =============================================================================== feasibility
def test_feas_status_boundaries_and_percent_text():
    df = make_df({"A": tensile_recs(3, 4), "B": tensile_recs(5, 5), "C": tensile_recs(1, 4),
                  "D": tensile_recs(9, 10), "E": tensile_recs(5, 10), "F": tensile_recs(4, 10),
                  "G": tensile_recs(0, 10), "H": tensile_recs(33, 37), "I": tensile_recs(897, 1000),
                  "J": tensile_recs(90, 100)})
    f = G.grade_feasibility(df, {"min_tensile": 300}).set_index("Material_Name")
    exp = {"A": ("partial", "75% (3 of 4 records)"), "B": ("meets", "100% (5 of 5 records)"),
           "C": ("few", "25% (1 of 4 records)"), "D": ("meets", "90% (9 of 10 records)"),     # 90% boundary
           "E": ("partial", "50% (5 of 10 records)"), "F": ("few", "40% (4 of 10 records)"),  # 50% boundary
           "G": ("none", "0% (0 of 10 records)"),
           "H": ("partial", "89% (33 of 37 records)"),          # 89.19% is shown as 89%, never 90%
           "I": ("partial", "89% (897 of 1000 records)"),       # 89.7% is shown as 89%
           "J": ("meets", "90% (90 of 100 records)")}
    for g, (code, text) in exp.items():
        assert f.loc[g, "status_code"] == code, (g, f.loc[g, "status_code"])
        assert f.loc[g, "records_text"] == text, (g, f.loc[g, "records_text"])
        assert f.loc[g, "status_label"] == L.STATUS_LABELS[code]
    assert abs(f.loc["A", "pass_share"] - 0.75) < 1e-15 and f.loc["G", "n_pass"] == 0


def test_feas_thresholds_use_exact_rational_arithmetic():
    # (passing, records, theta_meets, theta_partial, expected status): every case sits exactly on, or one record
    # either side of, a threshold; decimals such as 0.9, 0.7, 0.35 are compared as exact fractions.
    cases = [(27, 30, 0.9, 0.1, "meets"), (26, 30, 0.9, 0.1, "partial"),
             (14, 20, 0.7, 0.1, "meets"), (13, 20, 0.7, 0.1, "partial"),
             (7, 20, 1.0, 0.35, "partial"), (7, 20, 1.0, 0.36, "few"),
             (3, 10, 1.0, 0.3, "partial"), (29, 100, 1.0, 0.3, "few"), (30, 100, 1.0, 0.3, "partial"),
             (1, 3, 1.0, 0.3333, "partial"), (1, 3, 1.0, 0.34, "few"),
             (9, 10, 0.9, 0.5, "meets"), (5, 10, 0.9, 0.5, "partial"), (4, 10, 0.9, 0.5, "few")]
    for p, n, tm, tp, code in cases:
        got = G.grade_feasibility(make_df({"X": tensile_recs(p, n)}), {"min_tensile": 300},
                                  theta_meets=tm, theta_partial=tp)
        assert got.iloc[0]["status_code"] == code, (p, n, tm, tp, got.iloc[0]["status_code"])


def test_feas_no_requirements_means_every_record_meets():
    f = G.grade_feasibility(DF)
    assert len(f) == 24 and (f["pass_share"] == 1.0).all() and (f["status_code"] == "meets").all()
    assert (f["limiting_keys"].apply(len) == 0).all() and (f["limiting_text"] == L.NO_LIMITING).all()


def test_feas_all_tied_limiting_requirements_are_reported():
    keys = list(G.REQUIREMENTS)
    cases = [
        (dict(tensile=5), ("min_tensile",)),                                         # single lowest
        (dict(tensile=5, cost=5), ("min_tensile", "max_cost")),                      # two-way tie
        (dict(yld=3, dens=3, temp=3), ("min_yield", "min_temp_capability", "max_density")),   # three-way tie
        (dict(), ()),                                                                # all 100% -> none
        (dict(tensile=0, yld=0), ("min_tensile", "min_yield")),                      # tie at 0%
        (dict(tensile=4, yld=4, cost=4, dens=4, temp=4), tuple(keys)),               # all five tied
        (dict(tensile=6, cost=4), ("max_cost",)),                                    # only the lowest, not both
    ]
    for kw, expected in cases:
        f = G.grade_feasibility(make_df({"G": counts_grade(**kw)}), CONS5).iloc[0]
        assert f["limiting_keys"] == expected, (kw, f["limiting_keys"])
        own = {k: int(round(f[f"share_{k}"] * f["n_records"])) for k in keys}
        assert f["limiting_text"] == L.limiting_text(expected, own, int(f["n_records"]))
    two = G.grade_feasibility(make_df({"G": counts_grade(tensile=5, cost=5)}), CONS5).iloc[0]["limiting_text"]
    assert two == ("Minimum tensile strength: 50% (5 of 10 records); Maximum cost: 50% (5 of 10 records)"
                   " - tied at the same share")
    for k in keys:                                  # per-requirement shares are exposed
        assert f"share_{k}" in G.grade_feasibility(make_df({"G": counts_grade()}), CONS5).columns


def test_feas_limiting_requirements_visible_in_ranked_and_not_ranked_tables():
    df = make_df({"Partial": counts_grade(tensile=6, cost=6), "Fine": counts_grade(), "Low": counts_grade(tensile=2, dens=2)})
    ranked, not_ranked, meta = G.rank_grades(df, W_EQ, CONS5)
    assert ranked.set_index("Material_Name").loc["Partial", "limiting_keys"] == ("min_tensile", "max_cost")
    row = not_ranked.set_index("Material_Name").loc["Low"]
    assert row["limiting_keys"] == ("min_tensile", "max_density") and "tied" in row["limiting_text"]


def test_feas_empty_pool_messages():
    df = make_df({"P": counts_grade(tensile=3), "Q": counts_grade(tensile=2)})
    ranked, not_ranked, meta = G.rank_grades(df, W_EQ, CONS5)
    assert ranked.empty and len(not_ranked) == 2 and meta["n_ranked"] == 0
    assert meta["message"] == ("No material grade has at least 50% of its dataset records meeting these requirements. "
                               "Closest: P - 30% (3 of 10 records). "
                               "Limiting requirement(s) for P: Minimum tensile strength: 30% (3 of 10 records).")
    tied = make_df({"P": counts_grade(tensile=3), "R": counts_grade(tensile=3), "Q": counts_grade(tensile=2)})
    msg = G.rank_grades(tied, W_EQ, CONS5)[2]["message"]
    assert "Closest (tied at the same share): P - 30% (3 of 10 records); R - 30% (3 of 10 records)." in msg
    assert "Limiting requirement(s) for P: Minimum tensile strength: 30% (3 of 10 records)." in msg
    assert "Limiting requirement(s) for R: Minimum tensile strength: 30% (3 of 10 records)." in msg
    none = make_df({"P": counts_grade(tensile=0)})
    assert G.rank_grades(none, W_EQ, CONS5)[2]["message"] == L.NO_RECORDS_MESSAGE
    assert G.rank_grades(DF, W_GE, dict(min_tensile=10000))[2]["message"] == L.NO_RECORDS_MESSAGE


def test_feas_requirement_semantics_are_inclusive_like_legacy_engine():
    df = make_df({"X": [{"Tensile_Strength_MPa": 300.0, "Cost_USD_per_kg": 20.0, "Density_g_cm3": 8.0,
                         "Yield_Strength_MPa": 300.0, "Max_Service_Temp_C": 400.0}]})
    f = G.grade_feasibility(df, CONS5).iloc[0]
    assert f["n_pass"] == 1                       # exactly equal to every limit -> passes (>= and <=)


# =============================================================================== validation
def test_valid_constraints_and_thresholds():
    assert G.normalise_constraints({"max_cost": float("inf")})["max_cost"] == float("inf")
    for bad in ({"nope": 1}, {"min_tensile": float("nan")}, {"min_tensile": -1}, {"max_cost": -0.5},
                {"min_tensile": float("inf")}, {"min_yield": True}, {"max_density": "5"}, {"max_cost": None}):
        assert _raises(lambda b=bad: G.normalise_constraints(b)), bad
    for bad in ({"partial": 0.9, "meets": 0.5}, {"partial": 0}, {"partial": -0.1}, {"meets": 1.01},
                {"meets": float("nan")}, {"partial": True}, {"foo": 0.5}, {"partial": "0.5"}):
        assert _raises(lambda b=bad: G.normalise_thresholds(b)), bad
    assert G.normalise_thresholds({"partial": 0.9, "meets": 0.9}) == {"meets": 0.9, "partial": 0.9}  # equal is allowed
    assert G.normalise_thresholds() == {"meets": 0.90, "partial": 0.50}


def test_valid_dataframe_and_weights():
    good = make_df({"A": tensile_recs(2, 2), "B": tensile_recs(2, 2)})
    assert _raises(lambda: G.grade_feasibility(good.drop(columns=["Density_g_cm3"])))
    assert _raises(lambda: G.grade_feasibility(good.iloc[0:0]))
    nan = good.copy(); nan.loc[0, "Cost_USD_per_kg"] = np.nan
    assert _raises(lambda: G.grade_feasibility(nan))
    inf = good.copy(); inf.loc[0, "Cost_USD_per_kg"] = np.inf
    assert _raises(lambda: G.grade_feasibility(inf))
    two_cat = good.copy(); two_cat.loc[0, "Material_Category"] = "Other"
    assert _raises(lambda: G.grade_feasibility(two_cat))
    assert _raises(lambda: G.rank_grades(good, {k: v for k, v in W_EQ.items() if k != "Cost_USD_per_kg"}))
    assert _raises(lambda: G.rank_grades(good, {**W_EQ, "Cost_USD_per_kg": -1}))
    assert _raises(lambda: G.rank_grades(good, {**W_EQ, "Cost_USD_per_kg": float("nan")}))
    assert _raises(lambda: G.rank_grades(good, {c: 0.0 for c in CRITERIA}))
    assert _raises(lambda: G.rank_grades(good, {c: 1e308 for c in CRITERIA}))     # finite weights, infinite sum
    assert _raises(lambda: G.rank_grades(good, [1, 2, 3]))
    for bad in (0, -1, 1.5, True, "3"):
        assert _raises(lambda b=bad: G.rank_grades(good, W_EQ, top_n=b)), bad


# =============================================================================== matrix and ranking
def test_matrix_one_row_per_grade_mean_over_all_records():
    m = G.grade_decision_matrix(DF)
    assert len(m) == 24 and m.index.is_unique and list(m.columns) == list(CRITERIA)
    pd.testing.assert_frame_equal(m, DF.groupby("Material_Name")[list(CRITERIA)].mean())
    # failing records are included in the mean (matrix is NOT conditioned on the requirements)
    df = make_df({"X": tensile_recs(1, 2, 500.0, 100.0), "Y": tensile_recs(2, 2)})
    ranked, _, _ = G.rank_grades(df, W_EQ, {"min_tensile": 300}, thresholds={"partial": 0.5})
    assert ranked.set_index("Material_Name").loc["X", "Tensile_Strength_MPa"] == 300.0
    assert _raises(lambda: G.grade_decision_matrix(DF, ["No such grade"]))
    assert list(G.grade_decision_matrix(DF, ["Brass", "Aluminum 7075"]).index) == ["Brass", "Aluminum 7075"]


def test_rank_hand_calculation_grade_level_closeness():
    """Grade means (tensile, cost) = X (2,1), Y (3,4), Z (6,8), weights 0.6 / 0.4 (tensile benefit, cost = cost).
    Same numbers as the TOPSIS hand calculation: closeness 0.475728 / 0.405247 / 0.524272 (to 1e-6)."""
    df = make_df({"X": [{"Tensile_Strength_MPa": 1, "Cost_USD_per_kg": 0.5}, {"Tensile_Strength_MPa": 3, "Cost_USD_per_kg": 1.5}],
                  "Y": [{"Tensile_Strength_MPa": 2, "Cost_USD_per_kg": 3}, {"Tensile_Strength_MPa": 4, "Cost_USD_per_kg": 5}],
                  "Z": [{"Tensile_Strength_MPa": 5, "Cost_USD_per_kg": 7}, {"Tensile_Strength_MPa": 7, "Cost_USD_per_kg": 9}]})
    assert BENEFIT_FLAGS["Tensile_Strength_MPa"] and not BENEFIT_FLAGS["Cost_USD_per_kg"]
    w = {c: 0.0 for c in CRITERIA}; w["Tensile_Strength_MPa"] = 0.6; w["Cost_USD_per_kg"] = 0.4
    ranked, not_ranked, meta = G.rank_grades(df, w)
    r = ranked.set_index("Material_Name")
    for g, v in {"X": 0.475728, "Y": 0.405247, "Z": 0.524272}.items():
        assert abs(r.loc[g, "closeness"] - v) < 1e-6, (g, r.loc[g, "closeness"])
        assert r.loc[g, "closeness_display"] == f"{v:.3f}"
    assert list(ranked["Material_Name"]) == ["Z", "X", "Y"] and list(ranked["position"]) == [1, 2, 3]
    assert meta["closeness_na_reason"] is None and meta["pool_order"] == ["Z", "X", "Y"] and not_ranked.empty


def test_rank_grade_level_result_unchanged_when_a_grades_records_are_replicated():
    base = {"X": [{"Tensile_Strength_MPa": 1, "Cost_USD_per_kg": 0.5}, {"Tensile_Strength_MPa": 3, "Cost_USD_per_kg": 1.5}],
            "Y": [{"Tensile_Strength_MPa": 2, "Cost_USD_per_kg": 3}, {"Tensile_Strength_MPa": 4, "Cost_USD_per_kg": 5}],
            "Z": [{"Tensile_Strength_MPa": 5, "Cost_USD_per_kg": 7}, {"Tensile_Strength_MPa": 7, "Cost_USD_per_kg": 9}]}
    rep = {**base, "X": base["X"] * 3, "Z": base["Z"] * 5}
    w = {c: 0.0 for c in CRITERIA}; w["Tensile_Strength_MPa"] = 0.6; w["Cost_USD_per_kg"] = 0.4
    cols = ["Material_Name", "position", "closeness", "pass_share", "status_code"] + list(CRITERIA)
    for cons in (None, {"min_tensile": 2}):
        a = G.rank_grades(make_df(base), w, cons, thresholds={"partial": 0.4})[0][cols]
        b = G.rank_grades(make_df(rep), w, cons, thresholds={"partial": 0.4})[0][cols]
        pd.testing.assert_frame_equal(a, b)


def test_rank_ties_share_position_and_are_ordered_by_share_then_name():
    # Alpha and Zeta have the same grade mean (400) but different shares (50% vs 100%); Third is clearly best.
    df = make_df({"Alpha": [{"Tensile_Strength_MPa": 200}, {"Tensile_Strength_MPa": 600}],
                  "Zeta": [{"Tensile_Strength_MPa": 400}, {"Tensile_Strength_MPa": 400}],
                  "Third": [{"Tensile_Strength_MPa": 1000}, {"Tensile_Strength_MPa": 1000}]})
    ranked, _, meta = G.rank_grades(df, only({"Tensile_Strength_MPa"}), {"min_tensile": 300})
    assert list(ranked["Material_Name"]) == ["Third", "Zeta", "Alpha"]       # Zeta before Alpha: higher share beats name
    assert list(ranked["position"]) == [1, 2, 2]                              # competition ranking, tie shares 2
    assert meta["tied_for_first"] == []
    # equal share and equal closeness -> grade name A-Z
    df2 = make_df({"B_twin": tensile_recs(2, 2, 500.0), "A_twin": tensile_recs(2, 2, 500.0),
                   "Best": tensile_recs(2, 2, 900.0)})
    r2, _, m2 = G.rank_grades(df2, only({"Tensile_Strength_MPa"}))
    assert list(r2["Material_Name"]) == ["Best", "A_twin", "B_twin"] and list(r2["position"]) == [1, 2, 2]
    # tied for first place is reported
    df3 = make_df({"B_twin": tensile_recs(2, 2, 900.0), "A_twin": tensile_recs(2, 2, 900.0), "Low": tensile_recs(2, 2, 100.0)})
    r3, _, m3 = G.rank_grades(df3, only({"Tensile_Strength_MPa"}))
    assert list(r3["position"]) == [1, 1, 3] and m3["tied_for_first"] == ["A_twin", "B_twin"]


def test_rank_closeness_is_na_for_single_or_identical_candidates_never_zero():
    zero_like = {"0", "0.0", "0.00", "0.000", "0.0000", "0.000000"}
    # one candidate
    one = make_df({"P": counts_grade(), "Q": counts_grade(tensile=0)})
    r, nr, m = G.rank_grades(one, W_EQ, CONS5)
    assert len(r) == 1 and np.isnan(r.iloc[0]["closeness"]) and r.iloc[0]["position"] == 1
    assert r.iloc[0]["closeness_display"] == L.NA_SINGLE and m["closeness_na_reason"] == "single"
    # identical candidates
    ident = make_df({"B": counts_grade(), "A": counts_grade()})
    r, _, m = G.rank_grades(ident, W_EQ, CONS5)
    assert r["closeness"].isna().all() and list(r["position"]) == [1, 1] and list(r["Material_Name"]) == ["A", "B"]
    assert (r["closeness_display"] == L.NA_IDENTICAL).all() and m["closeness_na_reason"] == "identical"
    # candidates that differ only in a ZERO-weighted criterion are identical for ranking purposes
    diff = make_df({"A": [{"Fatigue_Strength_MPa": 100.0}] * 3, "B": [{"Fatigue_Strength_MPa": 900.0}] * 3})
    r, _, m = G.rank_grades(diff, only({"Tensile_Strength_MPa"}))
    assert r["closeness"].isna().all() and m["closeness_na_reason"] == "identical"
    r, _, m = G.rank_grades(diff, only({"Fatigue_Strength_MPa"}))                 # weighted -> real numbers
    assert r["closeness"].notna().all() and m["closeness_na_reason"] is None
    # never rendered as zero
    for frame in (G.rank_grades(one, W_EQ, CONS5)[0], G.rank_grades(ident, W_EQ, CONS5)[0]):
        assert not set(frame["closeness_display"]) & zero_like
    # a genuine 0.0 closeness (dominated grade among real differences) is a number, not n/a
    dom = make_df({"Best": tensile_recs(2, 2, 900.0), "Mid": tensile_recs(2, 2, 500.0), "Worst": tensile_recs(2, 2, 100.0)})
    r, _, _ = G.rank_grades(dom, only({"Tensile_Strength_MPa"}))
    worst = r.set_index("Material_Name").loc["Worst"]
    assert worst["closeness"] == 0.0 and worst["closeness_display"] == "0.000" and worst["position"] == 3
    # two identical grades plus one different: closeness exists
    mixed = make_df({"A": tensile_recs(2, 2, 500.0), "B": tensile_recs(2, 2, 500.0), "C": tensile_recs(2, 2, 900.0)})
    assert G.rank_grades(mixed, only({"Tensile_Strength_MPa"}))[0]["closeness"].notna().all()


def test_rank_mean_values_flag_for_partially_feasible_grade():
    recs = [{"Tensile_Strength_MPa": 500.0}] * 6 + [{"Tensile_Strength_MPa": 0.0}] * 4   # 60% pass, mean 300 < 500
    ok = [{"Tensile_Strength_MPa": 900.0}] * 10
    r, _, _ = G.rank_grades(make_df({"Mixed": recs, "Good": ok}), W_EQ, {"min_tensile": 500})
    r = r.set_index("Material_Name")
    assert r.loc["Mixed", "status_code"] == "partial" and not r.loc["Mixed", "mean_meets_requirements"]
    assert r.loc["Good", "mean_meets_requirements"]


def test_rank_top_n_trims_without_changing_positions_or_pool():
    full, _, mf = G.rank_grades(DF, W_GE)
    top5, _, m5 = G.rank_grades(DF, W_GE, top_n=5)
    assert len(top5) == 5 and list(top5["Material_Name"]) == list(full["Material_Name"][:5])
    assert list(top5["position"]) == list(full["position"][:5]) and m5["pool_order"] == mf["pool_order"] and len(mf["pool_order"]) == 24
    assert len(G.rank_grades(DF, W_GE, top_n=100)[0]) == 24


def test_rank_does_not_mutate_inputs():
    d0, w0 = DF.copy(), copy.deepcopy(W_GE)
    G.rank_grades(DF, W_GE, KW_REAL)
    assert DF.equals(d0) and W_GE == w0


# =============================================================================== real data (read-only)
def test_real_requirement_set_counts_and_statuses():
    ranked, not_ranked, meta = G.rank_grades(DF, W_GE, KW_REAL)
    assert list(ranked["Material_Name"]) == ["Aluminum 7075", "Glass Fiber Reinforced Polymer (GFRP)",
                                              "Aluminum Metal Matrix Composite"]
    r = ranked.set_index("Material_Name")
    assert r.loc["Aluminum 7075", "records_text"] == "100% (41 of 41 records)"
    assert r.loc["Glass Fiber Reinforced Polymer (GFRP)", "records_text"] == "100% (41 of 41 records)"
    assert r.loc["Aluminum Metal Matrix Composite", "records_text"] == "62% (23 of 37 records)"
    assert r.loc["Aluminum Metal Matrix Composite", "status_label"] == L.STATUS_PARTIAL
    n = not_ranked.set_index("Material_Name")
    assert n.loc["Aluminum 6061", "records_text"] == "6% (2 of 31 records)" and n.loc["Aluminum 6061", "status_code"] == "few"
    assert n.loc["Silicon Carbide (SiC)", "records_text"] == "2% (1 of 42 records)"
    assert n.loc["Alumina Ceramic (Al2O3)", "status_code"] == "none"
    assert meta["n_ranked"] == 3 and meta["n_not_ranked"] == 21 and len(not_ranked) == 21
    assert list(not_ranked["pass_share"]) == sorted(not_ranked["pass_share"], reverse=True)   # listed by share
    assert abs(r.loc["Aluminum 7075", "closeness"] - 0.770) < 5e-4


def test_real_no_requirements_top_grades_per_profile():
    expected = {"General Engineering": "High Carbon Steel", "Automotive": "Carbon Fiber Reinforced Polymer (CFRP)",
                "Aerospace": "Carbon Fiber Reinforced Polymer (CFRP)", "Biomedical": "Titanium Ti-6Al-4V",
                "Marine": "Titanium Ti-6Al-4V", "Manufacturing": "High Carbon Steel"}
    assert set(expected) == set(APPLICATION_PROFILES)
    for prof, top in expected.items():
        w, _ = get_profile_weights(prof)
        ranked, not_ranked, meta = G.rank_grades(DF, w)
        assert ranked.iloc[0]["Material_Name"] == top, (prof, ranked.iloc[0]["Material_Name"])
        assert len(ranked) == 24 and not_ranked.empty and (ranked["status_code"] == "meets").all()
        assert list(ranked["position"]) == sorted(ranked["position"]) and ranked["position"].min() == 1


# =============================================================================== resampling sensitivity
def _ref_closeness(M, w, flags):
    """Plain-python TOPSIS (independent of topsis.py)."""
    n, m = len(M), len(M[0])
    norm = [math.sqrt(sum(M[i][j] ** 2 for i in range(n))) for j in range(m)]
    ws = [w[j] / sum(w) for j in range(m)]
    V = [[ws[j] * M[i][j] / norm[j] for j in range(m)] for i in range(n)]
    best = [(max if flags[j] else min)(V[i][j] for i in range(n)) for j in range(m)]
    worst = [(min if flags[j] else max)(V[i][j] for i in range(n)) for j in range(m)]
    out = []
    for i in range(n):
        db = math.sqrt(sum((V[i][j] - best[j]) ** 2 for j in range(m)))
        dw = math.sqrt(sum((V[i][j] - worst[j]) ** 2 for j in range(m)))
        out.append(round(dw / (db + dw), 6) if db + dw > 0 else 0.0)
    return out


def _ref_resample(df, pool_order, w, n_boot, seed):
    names = sorted(pool_order)
    tie = [pool_order.index(g) for g in names]
    groups = {g: df[df.Material_Name == g].sort_values("Material_ID")[list(CRITERIA)].to_numpy(float) for g in names}
    wl, fl = [w[c] for c in CRITERIA], [BENEFIT_FLAGS[c] for c in CRITERIA]
    rng = np.random.default_rng(seed)
    ranks = []
    for _ in range(n_boot):
        means = [groups[g][rng.integers(0, len(groups[g]), len(groups[g]))].mean(axis=0).tolist() for g in names]
        cc = _ref_closeness(means, wl, fl)
        order = sorted(range(len(names)), key=lambda i: (-cc[i], tie[i]))
        r = [0] * len(names)
        for pos, i in enumerate(order, 1):
            r[i] = pos
        ranks.append(r)
    ranks = np.array(ranks)
    low = [sorted(ranks[:, j])[int(math.floor(0.05 * (n_boot - 1)))] for j in range(len(names))]
    high = [sorted(ranks[:, j])[int(math.ceil(0.95 * (n_boot - 1)))] for j in range(len(names))]
    return names, ranks, low, high


def _noisy_df(seed=123, n_grades=4, n_rec=7):
    """Overlapping grades (similar means, noisy records) so that rankings genuinely vary across resamples."""
    rng = np.random.default_rng(seed)
    grades = {}
    for k in range(n_grades):
        recs = []
        for _ in range(n_rec):
            recs.append({"Tensile_Strength_MPa": rng.normal(600, 120), "Yield_Strength_MPa": rng.normal(450, 90),
                         "Fatigue_Strength_MPa": rng.normal(250, 50), "Sustainability_Score_0to100": rng.normal(50, 12),
                         "Machinability_Index_1to10": rng.uniform(3, 8), "Cost_USD_per_kg": rng.uniform(4, 20),
                         "Density_g_cm3": rng.uniform(3, 8)})
        grades[f"G{k}"] = recs
    return make_df(grades)


def test_resample_matches_independent_reimplementation_with_same_seed():
    df = _noisy_df()
    order = ["G2", "G0", "G3", "G1"]
    n_boot, seed = 60, 7
    sens, meta = G.resampling_sensitivity(df, order, W_GE, n_boot=n_boot, seed=seed)
    names, ranks, low, high = _ref_resample(df, order, W_GE, n_boot, seed)
    got = sens.loc[names]
    assert list(got["first_place_count"]) == list((ranks == 1).sum(0))
    assert list(got["rank_low"]) == low and list(got["rank_high"]) == high
    assert list(sens.index) == order                                           # reported in main-ranking order
    assert 0 < got["first_place_count"].max() < n_boot                         # fixture really varies
    assert got["first_place_count"].sum() == n_boot                            # strict ranks: exactly one winner per resample
    assert list(sens["n_records"]) == [7, 7, 7, 7]
    assert meta["n_boot"] == n_boot and meta["seed"] == seed and meta["pool_fixed"] and meta["weights_fixed"]


def test_resample_deterministic_and_seed_dependent_and_defaults():
    df = _noisy_df()
    order = list(df.Material_Name.unique())
    a, ma = G.resampling_sensitivity(df, order, W_GE, n_boot=80, seed=42)
    b, _ = G.resampling_sensitivity(df, order, W_GE, n_boot=80, seed=42)
    c, _ = G.resampling_sensitivity(df, order, W_GE, n_boot=80, seed=43)
    pd.testing.assert_frame_equal(a, b)
    assert not a["first_place_count"].equals(c["first_place_count"]) or not a["rank_low"].equals(c["rank_low"])
    assert (G.DEFAULT_N_BOOT, G.DEFAULT_SEED) == (1000, 42)
    _, md = G.resampling_sensitivity(df, order, W_GE)
    assert md["n_boot"] == 1000 and md["seed"] == 42
    assert "1,000 times (seed 42)" in md["caption"]


def test_resample_result_independent_of_row_order_and_pool_list_order():
    df = _noisy_df()
    order = ["G1", "G3", "G0", "G2"]
    a, _ = G.resampling_sensitivity(df, order, W_GE, n_boot=60, seed=11)
    shuffled = df.sample(frac=1.0, random_state=5).reset_index(drop=True)
    b, _ = G.resampling_sensitivity(shuffled, order, W_GE, n_boot=60, seed=11)
    pd.testing.assert_frame_equal(a, b)                                        # canonical record order within a grade
    # permuting the pool list only changes tie-breaking; with no ties the counts are identical
    c, _ = G.resampling_sensitivity(df, order[::-1], W_GE, n_boot=60, seed=11)
    pd.testing.assert_frame_equal(a.sort_index(), c.sort_index())


def test_resample_zero_variance_ranks_never_change():
    df = make_df({"Low": tensile_recs(5, 5, 300.0), "Mid": tensile_recs(5, 5, 600.0), "High": tensile_recs(5, 5, 900.0)})
    w = only({"Tensile_Strength_MPa"})
    ranked, _, meta = G.rank_grades(df, w)
    sens, sm = G.resampling_sensitivity(df, meta["pool_order"], w, n_boot=50, seed=42)
    assert list(sens.index) == ["High", "Mid", "Low"]
    assert list(sens["rank_low"]) == list(sens["rank_high"]) == [1, 2, 3]
    assert list(sens["first_place_share"]) == [1.0, 0.0, 0.0]
    att = G.attach_sensitivity(ranked, sens, sm)
    assert att.iloc[0]["sensitivity_note"] == L.SENS_STABLE and list(att["sensitivity_note"][1:]) == ["", ""]


def test_resample_deterministic_tie_handling_in_every_iteration():
    """T1 and T2 are identical and have zero within-grade variance, so they tie in EVERY resample.
    The tie is broken by the main-result display order (pool_order), never by chance or by name."""
    recs = lambda v: [{"Tensile_Strength_MPa": v}] * 5  # noqa: E731
    df = make_df({"T1": recs(500.0), "T2": recs(500.0), "T3": recs(900.0)})
    w = only({"Tensile_Strength_MPa"})
    a, _ = G.resampling_sensitivity(df, ["T3", "T2", "T1"], w, n_boot=40, seed=1)
    assert a.loc["T3", "first_place_share"] == 1.0
    assert (a.loc["T2", ["rank_low", "rank_high"]] == 2).all() and (a.loc["T1", ["rank_low", "rank_high"]] == 3).all()
    b, _ = G.resampling_sensitivity(df, ["T3", "T1", "T2"], w, n_boot=40, seed=1)
    assert (b.loc["T1", ["rank_low", "rank_high"]] == 2).all() and (b.loc["T2", ["rank_low", "rank_high"]] == 3).all()
    # a tie for FIRST place: exactly one winner per resample, always the grade listed first
    top_tie = make_df({"T1": recs(900.0), "T2": recs(900.0), "T3": recs(100.0)})
    c, _ = G.resampling_sensitivity(top_tie, ["T2", "T1", "T3"], w, n_boot=40, seed=1)
    assert c["first_place_count"].sum() == 40 and c.loc["T2", "first_place_count"] == 40
    assert c.loc["T1", "first_place_count"] == 0
    flat = make_df({"A": recs(500.0), "B": recs(500.0)})
    d, _ = G.resampling_sensitivity(flat, ["B", "A"], w, n_boot=25, seed=3)
    assert d.loc["B", "first_place_count"] == 25 and d.loc["A", "first_place_count"] == 0
    e, _ = G.resampling_sensitivity(flat, ["A", "B"], w, n_boot=25, seed=3)
    assert e.loc["A", "first_place_count"] == 25 and e.loc["B", "first_place_count"] == 0


def test_resample_pool_and_weights_fixed_and_inputs_untouched():
    df = _noisy_df()
    d0, w0 = df.copy(), copy.deepcopy(W_GE)
    state = np.random.get_state()
    sens, meta = G.resampling_sensitivity(df, ["G3", "G1"], W_GE, n_boot=30, seed=2)   # pool is a subset: only those grades appear
    assert set(sens.index) == {"G3", "G1"} and df.equals(d0) and W_GE == w0
    after = np.random.get_state()
    assert state[0] == after[0] and (state[1] == after[1]).all() and state[2:] == after[2:]   # global RNG untouched
    assert (sens["rank_low"] >= 1).all() and (sens["rank_high"] <= 2).all()


def test_resample_overlapping_grades_are_sensitive_and_sum_to_one():
    rng = np.random.default_rng(99)
    P = [{"Tensile_Strength_MPa": float(v)} for v in rng.normal(500, 120, 12)]
    Q = [{"Tensile_Strength_MPa": float(v)} for v in rng.normal(500, 120, 12)]
    df = make_df({"P": P, "Q": Q})
    w = only({"Tensile_Strength_MPa"})
    ranked, _, meta = G.rank_grades(df, w)
    sens, sm = G.resampling_sensitivity(df, meta["pool_order"], w, n_boot=1000, seed=42)
    sh = sens["first_place_share"]
    assert abs(sh.sum() - 1.0) < 1e-12 and 0.15 < sh.min() and sh.max() < 0.85
    att = G.attach_sensitivity(ranked, sens, sm)
    assert att.iloc[0]["sensitivity_note"] in (L.SENS_CLOSE, L.SENS_SOME)
    assert att.iloc[1]["sensitivity_note"] == ""


def test_resample_display_thresholds_70_and_90_boundaries():
    assert L.sensitivity_note(1000, 1000) == L.SENS_STABLE
    assert L.sensitivity_note(900, 1000) == L.SENS_STABLE          # exactly 90% -> stable
    assert L.sensitivity_note(899, 1000) == L.SENS_SOME
    assert L.sensitivity_note(700, 1000) == L.SENS_SOME            # exactly 70% -> some sensitivity
    assert L.sensitivity_note(699, 1000) == L.SENS_CLOSE
    assert L.sensitivity_note(0, 1000) == L.SENS_CLOSE
    assert (L.sensitivity_note(180, 200), L.sensitivity_note(179, 200), L.sensitivity_note(140, 200),
            L.sensitivity_note(139, 200)) == (L.SENS_STABLE, L.SENS_SOME, L.SENS_SOME, L.SENS_CLOSE)
    assert (L.SENS_STABLE_MIN, L.SENS_SOME_MIN) == (90, 70)


def test_resample_single_candidate_is_not_applicable():
    df = make_df({"Only": tensile_recs(4, 4, 500.0)})
    sens, sm = G.resampling_sensitivity(df, ["Only"], W_EQ, n_boot=10, seed=1)
    assert sm["applicable"] is False and sens.iloc[0]["rank_low"] == sens.iloc[0]["rank_high"] == 1
    ranked, _, _ = G.rank_grades(df, W_EQ)
    att = G.attach_sensitivity(ranked, sens, sm)
    assert att.iloc[0]["rank_range_text"] == L.SENS_NOT_APPLICABLE and att.iloc[0]["sensitivity_note"] == L.SENS_NOT_APPLICABLE


def test_resample_attach_formats_and_note_only_on_top_row():
    df = _noisy_df()
    ranked, _, meta = G.rank_grades(df, W_GE)
    sens, sm = G.resampling_sensitivity(df, meta["pool_order"], W_GE, n_boot=100, seed=42)
    att = G.attach_sensitivity(ranked, sens, sm)
    assert (att["sensitivity_note"].iloc[1:] == "").all() and att.iloc[0]["sensitivity_note"] != ""
    for _, r in att.iterrows():
        assert r["first_place_text"] == f"{r['first_place_share'] * 100:.1f}%"
        assert r["rank_range_text"] == (str(r["rank_low"]) if r["rank_low"] == r["rank_high"] else f"{r['rank_low']}-{r['rank_high']}")


def test_resample_real_data_pipeline():
    ranked, _, meta = G.rank_grades(DF, W_GE, dict(min_yield=250))
    sens, sm = G.resampling_sensitivity(DF, meta["pool_order"], W_GE, n_boot=50, seed=42)
    assert list(sens.index) == meta["pool_order"] and sens["first_place_count"].sum() == 50
    assert sens["rank_low"].min() >= 1 and sens["rank_high"].max() <= len(meta["pool_order"])
    assert sm["experimental"] is True and sm["confidence_interval"] is False and sm["title"] == L.RESAMPLING_TITLE


def test_resample_invalid_arguments():
    df = _noisy_df()
    ok = ["G0", "G1"]
    bad_calls = [dict(pool_order=[]), dict(pool_order=["G0", "G0"]), dict(pool_order=["G0", "nope"]),
                 dict(pool_order=ok, n_boot=0), dict(pool_order=ok, n_boot=1.5), dict(pool_order=ok, n_boot=True),
                 dict(pool_order=ok, seed=-1), dict(pool_order=ok, seed=4.2), dict(pool_order=ok, seed=True)]
    for kw in bad_calls:
        order = kw["pool_order"]
        rest = {k: v for k, v in kw.items() if k != "pool_order"}
        assert _raises(lambda o=order, r=rest: G.resampling_sensitivity(df, o, W_GE, **r)), kw
    assert _raises(lambda: G.resampling_sensitivity(df, ok, {**W_GE, "Cost_USD_per_kg": -1}))


# =============================================================================== labels
FORBIDDEN = [r"\bsynthetic\b", r"\bv2\b", r"models_v2", r"\btuned\b", r"bundle", r"\bphase\b", r"\bphases\b",
             r"\bday\b", r"\bday ?\d", r"\bphase ?\d"]
NEGATED_ONLY = [r"probab", r"confidence interval", r"reliab", r"likelihood", r"\bchance\b"]


def _all_user_facing_strings():
    out = list(L.all_static_strings().values())
    ranked, not_ranked, meta = G.rank_grades(DF, W_GE, KW_REAL)
    sens, sm = G.resampling_sensitivity(DF, meta["pool_order"], W_GE, n_boot=20, seed=42)
    att = G.attach_sensitivity(ranked, sens, sm)
    for frame in (att, not_ranked):
        for col in frame.columns:
            for v in frame[col]:
                if isinstance(v, str):
                    out.append(v)
    out += [meta["message"] or "", sm["title"], sm["caption"], sm["tie_rule"], sm["scope_note"],
            sm["rank_footnote"]]
    out += [G.rank_grades(make_df({"P": counts_grade(tensile=3)}), W_EQ, CONS5, thresholds={"partial": 0.505})[2]["message"]]
    cnt = {k: 5 for k in G.REQUIREMENTS}
    out += [L.limiting_text(k, cnt, 10) for k in (["min_tensile"], ["min_tensile", "max_cost"], list(G.REQUIREMENTS), [])]
    out += [L.closeness_display(0.5), L.closeness_display(float("nan"), "single"), L.closeness_display(0, "identical")]
    out += [L.sensitivity_note(c, 1000) for c in (0, 700, 900)] + [L.records_text(23, 37), L.resampling_caption(1000, 42)]
    out += [L.MEAN_COLUMN_TEMPLATE.format(name="Tensile_Strength_MPa")]
    toy = make_df({"P": counts_grade(tensile=3)})
    out.append(G.rank_grades(toy, W_EQ, CONS5)[2]["message"])
    out.append(G.rank_grades(_tied_closest_df(), W_EQ, CONS5)[2]["message"])
    return out


def test_labels_no_internal_terminology_anywhere():
    for s in _all_user_facing_strings():
        low = s.lower()
        for pat in FORBIDDEN:
            assert not re.search(pat, low), (pat, s)


def test_labels_probability_and_confidence_wording_only_in_negated_disclaimers():
    caption_pattern = (re.escape(L.RESAMPLING_CAPTION_TEMPLATE)
                       .replace(re.escape("{n_boot:,}"), r"[\d,]+").replace(re.escape("{seed}"), r"\d+"))

    def is_disclaimer(text):      # the approved help text, or ANY rendering of the approved caption template
        return (text in (L.RECORDS_SHARE_HELP, L.RESAMPLING_CAPTION_TEMPLATE)
                or re.fullmatch(caption_pattern, text) is not None)
    assert is_disclaimer(L.resampling_caption(1000, 42)) and is_disclaimer(L.resampling_caption(20, 7))
    assert not is_disclaimer("The probability of passing is 62%.")
    negated = r"\bnot an? (probability|confidence interval)\b"
    seen = 0
    for s in _all_user_facing_strings():
        low = s.lower()
        if is_disclaimer(s):
            seen += 1
            for pat in (r"reliab", r"likelihood", r"\bchance\b"):
                assert not re.search(pat, low), (pat, s)
            assert len(re.findall(r"\b(probability|confidence interval)\b", low)) == len(re.findall(negated, low)) >= 1, s
        else:
            for pat in NEGATED_ONLY:
                assert not re.search(pat, low), (pat, s)
    assert seen >= 3          # help text + caption template + rendered captions were all actually inspected


def test_labels_approved_wording_is_present_verbatim():
    assert L.STATUS_LABELS == {"meets": "Meets requirements", "partial": "Partially meets requirements",
                               "few": "Not ranked: few records meet requirements",
                               "none": "Not ranked: no records meet requirements"}
    assert (L.VIEW_LABEL, L.VIEW_GRADES, L.VIEW_RECORDS) == ("Ranking basis", "Material grades (recommended)",
                                                            "Individual dataset records (advanced)")
    assert L.COL_RECORDS == "Records meeting requirements" and L.COL_CLOSENESS == "Closeness score"
    assert L.COL_RANK_RANGE == "Rank range (resampling)" and L.COL_FIRST_PLACE == "First place (resampling)"
    assert L.EXCLUDED_TITLE == "Not ranked" and L.MEAN_COLUMN_TEMPLATE == "Mean {name} (all records)"
    assert L.RECORDS_SHARE_HELP == ("Share of this grade's dataset records that meet all selected requirements. "
                                    "It describes the dataset only; it is not a probability that a real component made "
                                    "of this grade will meet the requirements.")
    assert L.CLOSENESS_HELP == ("Relative closeness to the best option among the candidates shown (0-1). It depends on "
                                "which candidates are included and is not an absolute performance rating.")
    assert L.RESAMPLING_TITLE == "Dataset-resampling sensitivity (experimental)"
    assert L.resampling_caption(1000, 42) == (
        "Re-ranks the grades after resampling each grade's dataset records 1,000 times (seed 42). It shows how "
        "sensitive the order is to the records in the dataset. It is not a confidence interval and has not been "
        "validated against real-world data.")
    assert L.RECORDS_VIEW_CAPTION.startswith("Ranks single dataset records; each grade is represented by its best-ranked record.")
    assert (L.SENS_STABLE, L.SENS_SOME, L.SENS_CLOSE) == ("Stable under resampling", "Some sensitivity to resampling", "Close call")
    assert "experimental" in L.RESAMPLING_TITLE.lower() and "dataset-resampling" in L.RESAMPLING_TITLE.lower()
    assert "not a confidence interval" in L.resampling_caption(5, 1) and "not been validated" in L.resampling_caption(5, 1)


def test_labels_helpers():
    assert L.records_text(23, 37) == "62% (23 of 37 records)" and L.records_text(2, 3) == "66% (2 of 3 records)"
    assert L.records_text(3, 3) == "100% (3 of 3 records)" and L.records_text(999, 1000) == "99% (999 of 1000 records)"
    assert L.closeness_display(0.77049) == "0.770" and L.closeness_display(0.0) == "0.000"
    assert L.closeness_display(float("nan"), "single") == L.NA_SINGLE
    assert L.closeness_display(float("nan"), "identical") == L.NA_IDENTICAL
    assert L.limiting_text([], {}, 10) == "none"
    assert L.limiting_text(["max_cost"], {"max_cost": 26}, 44) == "Maximum cost: 59% (26 of 44 records)"
    assert _raises(lambda: L.limiting_text(["not_a_key"], {"not_a_key": 1}, 10), KeyError)
    assert _raises(lambda: L.limiting_text(["max_cost"], {}, 10), KeyError)       # a share can never be omitted
    assert "not_a_key" not in L.REQUIREMENT_LABELS and set(L.REQUIREMENT_LABELS) == set(G.REQUIREMENTS)


# =============================================================================== Phase 1B corrections (regression)
def test_fix_limiting_requirement_shows_its_own_individual_share():
    """Correction 3: every limiting requirement is shown with its lowest individual share (floored %, counts)."""
    f = G.grade_feasibility(make_df({"S": counts_grade(n=10, tensile=6), "T": counts_grade(n=37, tensile=23, yld=37, cost=37, dens=37, temp=37)}), CONS5)
    f = f.set_index("Material_Name")
    assert f.loc["S", "limiting_text"] == "Minimum tensile strength: 60% (6 of 10 records)"
    assert f.loc["T", "limiting_text"] == "Minimum tensile strength: 62% (23 of 37 records)"
    # individual share differs from the combined share: tensile 6/10 and cost 6/10 but on different records
    recs = ([{"Tensile_Strength_MPa": 500.0, "Cost_USD_per_kg": 10.0}] * 3 + [{"Tensile_Strength_MPa": 500.0, "Cost_USD_per_kg": 50.0}] * 3
            + [{"Tensile_Strength_MPa": 100.0, "Cost_USD_per_kg": 10.0}] * 3 + [{"Tensile_Strength_MPa": 100.0, "Cost_USD_per_kg": 10.0}])
    row = G.grade_feasibility(make_df({"D": recs}), dict(min_tensile=300, max_cost=20)).iloc[0]
    assert row["records_text"] == "30% (3 of 10 records)"                      # combined share
    assert row["limiting_text"].startswith("Minimum tensile strength: 60% (6 of 10 records)")   # individual share
    assert "Maximum cost: 70% (7 of 10 records)" not in row["limiting_text"]


def test_fix_limiting_tied_requirements_each_carry_a_share_and_floor_the_percentage():
    f = G.grade_feasibility(make_df({"G": counts_grade(n=3, tensile=2, yld=2)}), CONS5).iloc[0]
    assert f["limiting_text"] == ("Minimum tensile strength: 66% (2 of 3 records); Minimum yield strength: 66% (2 of 3 records)"
                                  " - tied at the same share")                  # 66.7% shown as 66%, never 67%
    z = G.grade_feasibility(make_df({"G": counts_grade(tensile=0, yld=0)}), CONS5).iloc[0]
    assert z["limiting_text"].count("0% (0 of 10 records)") == 2
    three = G.grade_feasibility(make_df({"G": counts_grade(yld=3, dens=3, temp=3)}), CONS5).iloc[0]["limiting_text"]
    assert three.count("30% (3 of 10 records)") == 3 and three.endswith(" - tied at the same share")
    none = G.grade_feasibility(make_df({"G": counts_grade()}), CONS5).iloc[0]
    assert none["limiting_text"] == "none" and not none["limiting_keys"]       # still no limiting requirement at 100%


def test_fix_limiting_share_visible_in_ranked_and_not_ranked_tables_real_data():
    cons = dict(min_tensile=400, max_cost=8, min_temp_capability=200)           # Brass: combined 38% but lowest single 59%
    ranked, not_ranked, meta = G.rank_grades(DF, W_GE, cons)
    row = not_ranked.set_index("Material_Name").loc["Brass"]
    assert row["records_text"] == "38% (17 of 44 records)"
    assert row["limiting_text"] == "Minimum service temperature capability: 59% (26 of 44 records)"
    for tbl in (ranked, not_ranked):
        for _, r in tbl.iterrows():
            if r["limiting_keys"]:
                assert all(L.REQUIREMENT_LABELS[k] + ": " in r["limiting_text"] for k in r["limiting_keys"])
                low = min(r[f"share_{k}"] for k in G.REQUIREMENTS)
                assert all(abs(r[f"share_{k}"] - low) < 1e-12 for k in r["limiting_keys"])


def test_fix_empty_pool_message_has_no_nested_parentheses_and_balanced_punctuation():
    """Correction 1: the old text read 'Closest: P (30% (3 of 10 records); limiting requirement(s): X).'"""
    for df in (make_df({"P": counts_grade(tensile=3), "Q": counts_grade(tensile=2)}), _tied_closest_df()):
        msg = G.rank_grades(df, W_EQ, CONS5)[2]["message"]
        depth = 0
        for ch in msg:
            depth += ch == "("
            depth -= ch == ")"
            assert 0 <= depth <= 1, msg                                          # never nested, never unbalanced
        assert depth == 0 and "records)." in msg
        assert "; limiting" not in msg and "limiting requirement(s):" not in msg  # old in-parenthesis clause is gone
        assert msg.startswith("No material grade has at least 50% of its dataset records meeting these requirements. Closest")


def test_fix_empty_pool_tied_closest_grades_show_individual_percentages_and_counts():
    """Correction 2: P (3 of 10) and R (6 of 20) tie at 30%; each is shown with its OWN counts and limiting requirement."""
    ranked, not_ranked, meta = G.rank_grades(_tied_closest_df(), W_EQ, CONS5)
    assert ranked.empty and meta["n_ranked"] == 0 and len(not_ranked) == 3
    assert meta["message"] == (
        "No material grade has at least 50% of its dataset records meeting these requirements. "
        "Closest (tied at the same share): P - 30% (3 of 10 records); R - 30% (6 of 20 records). "
        "Limiting requirement(s) for P: Minimum tensile strength: 30% (3 of 10 records). "
        "Limiting requirement(s) for R: Maximum cost: 30% (6 of 20 records).")
    assert [c["name"] for c in meta["closest"]] == ["P", "R"]
    assert [(c["n_pass"], c["n_records"]) for c in meta["closest"]] == [(3, 10), (6, 20)]
    assert "Q" not in meta["message"]                                            # lower grades are not 'closest'


def test_fix_empty_pool_closest_tie_is_exact_and_order_independent():
    a = make_df({"P": counts_grade(tensile=3), "R": counts_grade(n=20, cost=6), "Q": counts_grade(tensile=2)})
    b = make_df({"Q": counts_grade(tensile=2), "R": counts_grade(n=20, cost=6), "P": counts_grade(tensile=3)})
    assert G.rank_grades(a, W_EQ, CONS5)[2]["message"] == G.rank_grades(b, W_EQ, CONS5)[2]["message"]
    # 3/10 = 30.00% vs 4/13 = 30.77%: NOT tied, so only the higher share is shown
    near = make_df({"P": counts_grade(tensile=3), "N": counts_grade(n=13, tensile=4)})
    m = G.rank_grades(near, W_EQ, CONS5)[2]
    assert [c["name"] for c in m["closest"]] == ["N"] and "tied" not in m["message"] and "P -" not in m["message"]
    assert "Closest: N - 30% (4 of 13 records)." in m["message"]                 # 30.77% is floored to 30%
    three = make_df({"A": counts_grade(tensile=2), "B": counts_grade(n=20, tensile=4), "C": counts_grade(n=30, tensile=6)})
    m3 = G.rank_grades(three, W_EQ, CONS5)[2]
    assert [c["name"] for c in m3["closest"]] == ["A", "B", "C"]
    assert ("A - 20% (2 of 10 records); B - 20% (4 of 20 records); C - 20% (6 of 30 records)") in m3["message"]


def test_fix_empty_pool_closest_grade_with_tied_limiting_requirements_and_other_cases():
    df = make_df({"P": counts_grade(tensile=3, cost=3)})
    msg = G.rank_grades(df, W_EQ, CONS5)[2]["message"]
    assert msg.endswith("Limiting requirement(s) for P: Minimum tensile strength: 30% (3 of 10 records); "
                        "Maximum cost: 30% (3 of 10 records) - tied at the same share.")
    # no record meets anything: unchanged message, no 'closest' entries
    r, nr, m = G.rank_grades(make_df({"P": counts_grade(tensile=0)}), W_EQ, CONS5)
    assert m["message"] == L.NO_RECORDS_MESSAGE and m["closest"] == []
    # non-empty pool: no message and no 'closest' entries
    m2 = G.rank_grades(make_df({"P": counts_grade()}), W_EQ, CONS5)[2]
    assert m2["message"] is None and m2["closest"] == []
    # custom partial threshold is quoted in the message
    m3 = G.rank_grades(make_df({"P": counts_grade(tensile=3)}), W_EQ, CONS5, thresholds={"partial": 0.6, "meets": 0.9})[2]
    assert m3["message"].startswith("No material grade has at least 60% of its dataset records")


# =============================================================================== final adjustments (footnote, percent format)
FOOTNOTE = ("Resampling uses strict ordinal ranks to produce a complete ordering. When scores tie, the displayed ranking "
            "order determines their resampling order. Therefore, tied grades may have different ordinal rank ranges.")


def test_fix_rank_footnote_wording_is_verbatim_and_delivered_with_the_sensitivity_result():
    assert L.RESAMPLING_RANK_FOOTNOTE == FOOTNOTE
    r, nr, meta = G.rank_grades(DF, W_GE, KW_REAL)
    for pool in (meta["pool_order"], meta["pool_order"][:1]):      # also when resampling is not applicable (one grade)
        _, sm = G.resampling_sensitivity(DF, pool, W_GE, n_boot=5, seed=1)
        assert sm["rank_footnote"] == FOOTNOTE
    # the footnote is separate text: the caption, tie rule and scope note are unchanged
    assert FOOTNOTE not in (sm["caption"] + sm["tie_rule"] + sm["scope_note"])


def test_fix_rank_conventions_unchanged_competition_in_table_strict_in_resampling():
    g, b, c, d = [{"Tensile_Strength_MPa": v} for v in (900.0, 500.0, 500.0, 100.0)]
    df = make_df({"Alpha": [g] * 5, "Beta": [b] * 5, "Gamma": [c] * 5, "Delta": [d] * 5})
    w = only(["Tensile_Strength_MPa"])
    r, _, meta = G.rank_grades(df, w)
    assert list(r["Material_Name"]) == ["Alpha", "Beta", "Gamma", "Delta"] and list(r["position"]) == [1, 2, 2, 4]
    s, _ = G.resampling_sensitivity(df, meta["pool_order"], w, n_boot=50)
    assert list(zip(s["rank_low"], s["rank_high"])) == [(1, 1), (2, 2), (3, 3), (4, 4)]


def test_fix_percent_text_whole_and_fractional_percentages():
    cases = {0.5: "50%", 0.505: "50.5%", 0.75: "75%", 0.9: "90%", 1: "100%", 1.0: "100%", 0.01: "1%", 0.001: "0.1%",
             0.995: "99.5%", 0.5049: "50.49%", 0.505: "50.5%", 0.0125: "1.25%", 0.8725: "87.25%", 0.00001: "0.001%"}
    for x, exp in cases.items():
        assert L.percent_text(x) == exp, (x, L.percent_text(x))
    # values whose binary product x*100 is not exactly the intended number (0.07*100 = 7.000000000000001)
    for k in range(1, 101):
        x = k / 100
        assert L.percent_text(x) == f"{k}%", (x, L.percent_text(x))
    for k in range(1, 1000):
        x = k / 1000
        exp = f"{k // 10}%" if k % 10 == 0 else f"{k / 10:.1f}%"
        assert L.percent_text(x) == exp, (x, L.percent_text(x))
    for x in (0.5, 0.505, 0.75, 0.9, 0.0125):
        t = L.percent_text(x)
        assert "e" not in t.lower() and not re.search(r"\.\d*0%", t) and not t.endswith(".%"), t   # no 50.0%, 50.50%, 5e-05
    assert _raises(lambda: L.percent_text(float("nan")))
    assert _raises(lambda: L.percent_text(float("inf")))


def test_fix_partial_threshold_formatting_in_message_and_boundary_behaviour():
    def msg(th, n_pass=3, n=10):
        df = make_df({"G": tensile_recs(n_pass, n)})
        return G.rank_grades(df, W_EQ, dict(min_tensile=300), thresholds={"partial": th, "meets": 1.0})
    for th, txt in ((0.5, "50%"), (0.505, "50.5%"), (0.75, "75%"), (0.6, "60%"), (0.07, "7%"), (0.995, "99.5%")):
        r, nr, m = msg(th, 1, 1000)                                  # 0.1% of records: below every threshold here
        assert m["message"].startswith(f"No material grade has at least {txt} of its dataset records meeting"), (th, m["message"])
    # default thresholds still say 50%
    assert G.rank_grades(make_df({"G": tensile_recs(3, 10)}), W_EQ, dict(min_tensile=300))[2]["message"].startswith(
        "No material grade has at least 50% of its")
    # boundary at a fractional threshold: 504/1000 (50.4%) is below 50.5% -> not ranked; 505/1000 -> ranked
    r, nr, m = msg(0.505, 504, 1000)
    assert r.empty and m["message"].startswith("No material grade has at least 50.5% of its")
    assert "Closest: G - 50% (504 of 1000 records)." in m["message"]            # displayed share floored, never reaches 50.5%
    r, nr, m = msg(0.505, 505, 1000)
    assert list(r["Material_Name"]) == ["G"] and m["message"] is None and nr.empty
    # exactly at / one record below a whole-percent threshold
    assert msg(0.75, 75, 100)[2]["message"] is None
    r, nr, m = msg(0.75, 74, 100)
    assert r.empty and "at least 75% of its" in m["message"] and "74% (74 of 100 records)" in m["message"]


def test_fix_no_feasible_message_signature_and_text_otherwise_unchanged():
    closest = [{"name": "P", "records_text": "30% (3 of 10 records)", "limiting_text": "Maximum cost: 30% (3 of 10 records)"}]
    assert L.no_feasible_message(0.5, closest) == (
        "No material grade has at least 50% of its dataset records meeting these requirements. Closest: P - 30% (3 of 10 records). "
        "Limiting requirement(s) for P: Maximum cost: 30% (3 of 10 records).")
    assert L.no_feasible_message(0.505, closest).startswith("No material grade has at least 50.5% of its dataset records")


# =============================================================================== legacy engine unchanged
def _legacy_digest():
    scen = [{}, dict(min_tensile=300, min_yield=200, max_density=5.0, max_cost=15.0), dict(min_temp_capability=300),
            dict(max_cost=10), dict(min_yield=250)]

    def rnd(o):
        if isinstance(o, float):
            return round(o, 9)
        if isinstance(o, dict):
            return {k: rnd(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [rnd(v) for v in o]
        return o
    out = {}
    for p in APPLICATION_PROFILES:
        w, res = get_profile_weights(p)
        out[p + "|w"] = rnd([list(w.values()), res["consistency_ratio"], res["lambda_max"]])
        for i, k in enumerate(scen):
            r, dm, err = recommend_materials_ahp_topsis(w, top_n=24, **k)
            out[f"{p}|{i}"] = None if r is None else rnd(r.reset_index().to_dict("list"))
    return hashlib.sha256(json.dumps(out, sort_keys=True, default=str).encode()).hexdigest()


def test_legacy_specimen_level_engine_output_unchanged():
    """6 profiles x 5 requirement sets (36 cases): shortlist, closeness, ranks, weights, CR, lambda_max.
    Digest pinned from the Phase 1 state, before grade_ranking.py existed."""
    assert _legacy_digest() == "04cc56cd83cadff8d41711a7d0e2ac101f2ab7b2638ede89950f29af52f63680"


def test_legacy_modules_do_not_import_the_new_modules():
    for f in ("topsis.py", "ahp.py", "recommend.py", "application_profiles.py"):
        assert "grade_ranking" not in (ROOT / "src" / f).read_text(), f


def test_dataset_unchanged():
    h = hashlib.sha256((ROOT / "data" / "materials_dataset.csv").read_bytes()).hexdigest()
    assert h == "44fd3670bbd16e609fdb74febe9cfb23ac5bd891d51b2ea57cb3ee8bb14eda25"
    assert DF.shape == (1000, 18) and DF["Material_Name"].nunique() == 24 and DF["Material_Category"].nunique() == 6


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
