"""
Phase 1 tests: TOPSIS / AHP correctness against independent hand calculations, weight handling,
edge cases (empty, equal criteria, invalid weights, impossible constraints, ties) and
documented limitations of the specimen-level ranking.

Run from the project root:  python tests/test_p1_ranking_validation.py      (also works with pytest)

Test naming:
  test_hand_*       values derived by hand / with exact fractions, independent of the project code
  test_invalid_*    inputs that must raise ValueError
  test_edge_*       degenerate-but-valid inputs; current behaviour pinned down
  test_known_limitation_*  CHARACTERISATION tests: they pin down current behaviour that is a documented
                    limitation. If a later phase changes the methodology (with approval) these are expected
                    to change and must be updated together with PHASE1_REPORT.md.
"""
import hashlib
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ahp import ahp_weights_from_pairwise, normalize_weights, weights_from_ranks  # noqa: E402
from application_profiles import (APPLICATION_PROFILES, BENEFIT_FLAGS, CRITERIA,  # noqa: E402
                                  get_profile_weights)
from recommend import load_materials, recommend_materials_ahp_topsis  # noqa: E402
from topsis import topsis  # noqa: E402

B2 = {"a": True, "b": False}


def _dm(rows, cols=("a", "b")):
    return pd.DataFrame(rows, columns=list(cols), index=[chr(65 + i) for i in range(len(rows))])


def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"expected {exc.__name__}, got {type(e).__name__}: {e}")
    raise AssertionError(f"expected {exc.__name__}, nothing raised")


# =============================== TOPSIS: hand calculations ===============================
def test_hand_topsis_three_alternatives_two_criteria():
    """
    Hand calculation (norms are exact integers: sqrt(2^2+3^2+6^2)=7, sqrt(1^2+4^2+8^2)=9).
      criterion a (benefit, w=0.6): 2,3,6      criterion b (cost, w=0.4): 1,4,8
      normalised  A=(2/7, 1/9)  B=(3/7, 4/9)  C=(6/7, 8/9)
      weighted    A=(0.171429, 0.044444)  B=(0.257143, 0.177778)  C=(0.514286, 0.355556)
      ideal best  = (max a, min b) = (0.514286, 0.044444)   ideal worst = (min a, max b) = (0.171429, 0.355556)
      A: D+=0.342857  D-=0.311111  -> C=0.475728      (B: 0.405247, C: 0.524272 by the same steps)
    Expected values below were produced with exact fractions + math.sqrt, not with the project code.
    """
    r = topsis(_dm([[2, 1], [3, 4], [6, 8]]), {"a": 0.6, "b": 0.4}, B2)
    exp = {"A": 0.475728, "B": 0.405247, "C": 0.524272}
    for k, v in exp.items():
        assert abs(r.loc[k, "Closeness_Coefficient"] - v) < 1e-6, (k, r.loc[k, "Closeness_Coefficient"], v)
    assert list(r.index) == ["C", "A", "B"] and list(r.TOPSIS_Rank) == [1, 2, 3]


def test_hand_topsis_independent_reimplementation_random_matrices():
    """Plain-python re-implementation (no numpy broadcasting) agrees with topsis() on random matrices."""
    rng = np.random.default_rng(7)
    for _ in range(25):
        n, m = int(rng.integers(2, 9)), int(rng.integers(2, 6))
        X = rng.uniform(0.5, 50, size=(n, m))
        w = rng.uniform(0.1, 1, size=m)
        flags = {f"c{j}": bool(rng.integers(0, 2)) for j in range(m)}
        df = pd.DataFrame(X, columns=list(flags), index=[f"r{i}" for i in range(n)])
        res = topsis(df, dict(zip(flags, w)), flags)
        ws = [x / sum(w) for x in w]
        col_norm = [math.sqrt(sum(X[i][j] ** 2 for i in range(n))) for j in range(m)]
        V = [[ws[j] * X[i][j] / col_norm[j] for j in range(m)] for i in range(n)]
        best = [(max if flags[f"c{j}"] else min)(V[i][j] for i in range(n)) for j in range(m)]
        worst = [(min if flags[f"c{j}"] else max)(V[i][j] for i in range(n)) for j in range(m)]
        for i in range(n):
            db = math.sqrt(sum((V[i][j] - best[j]) ** 2 for j in range(m)))
            dw = math.sqrt(sum((V[i][j] - worst[j]) ** 2 for j in range(m)))
            assert abs(res.loc[f"r{i}", "Closeness_Coefficient"] - dw / (db + dw)) < 1e-6


def test_topsis_invariances_and_bounds():
    base = _dm([[2, 1], [3, 4], [6, 8]])
    r0 = topsis(base, {"a": 0.6, "b": 0.4}, B2).Closeness_Coefficient.sort_index()
    # weights are re-normalised: scaling all weights changes nothing
    r1 = topsis(base, {"a": 6, "b": 4}, B2).Closeness_Coefficient.sort_index()
    assert np.allclose(r0, r1)
    # vector normalisation: rescaling one criterion's unit changes nothing
    scaled = base.copy(); scaled["a"] *= 1000
    assert np.allclose(r0, topsis(scaled, {"a": 0.6, "b": 0.4}, B2).Closeness_Coefficient.sort_index())
    # row order does not matter
    assert np.allclose(r0, topsis(base.iloc[::-1], {"a": 0.6, "b": 0.4}, B2).Closeness_Coefficient.sort_index())
    # closeness within [0, 1]
    assert ((r0 >= 0) & (r0 <= 1)).all()
    # benefit/cost direction matters
    flipped = topsis(base, {"a": 0.6, "b": 0.4}, {"a": False, "b": True})
    assert flipped.index[0] != topsis(base, {"a": 0.6, "b": 0.4}, B2).index[0]


def test_topsis_dominant_and_dominated_alternatives():
    r = topsis(_dm([[10, 1], [5, 3], [2, 9]]), {"a": 1, "b": 1}, B2)     # A dominates, C is dominated
    assert r.index[0] == "A" and abs(r.loc["A", "Closeness_Coefficient"] - 1.0) < 1e-9
    assert r.index[-1] == "C" and abs(r.loc["C", "Closeness_Coefficient"]) < 1e-9


def test_topsis_constant_criterion_has_no_influence():
    base = _dm([[2, 1], [3, 4], [6, 8]])
    r0 = topsis(base, {"a": 0.6, "b": 0.4}, B2).Closeness_Coefficient.sort_index()
    with_const = base.copy(); with_const["k"] = 5.0
    r1 = topsis(with_const, {"a": 0.6, "b": 0.4, "k": 0.7}, {**B2, "k": True}).Closeness_Coefficient.sort_index()
    # the constant column changes the weight normalisation (0.7/1.7 of the mass is now inert) -> same ORDER,
    # and identical distances scaled by the same factor, so closeness is unchanged
    assert np.allclose(r0, r1)


# =============================== TOPSIS: edge cases ===============================
def test_edge_single_alternative_and_all_identical():
    """Closeness is undefined (D+ = D- = 0). The code returns 0.0 with rank 1 for every alternative.
    This is pinned here as current behaviour; see PHASE1_REPORT (a 0.0 closeness must not be read as 'worst')."""
    for rows in ([[1, 2]], [[1, 2], [1, 2], [1, 2]]):
        r = topsis(_dm(rows), {"a": 1, "b": 1}, B2)
        assert (r.Closeness_Coefficient == 0.0).all() and (r.TOPSIS_Rank == 1).all()


def test_edge_equal_criteria_equal_weights_symmetric():
    """Two alternatives that are mirror images on two equally weighted benefit criteria tie exactly."""
    r = topsis(_dm([[1, 4], [4, 1], [2, 2]]), {"a": 1, "b": 1}, {"a": True, "b": True})
    assert r.loc["A", "Closeness_Coefficient"] == r.loc["B", "Closeness_Coefficient"]
    assert r.loc["A", "TOPSIS_Rank"] == r.loc["B", "TOPSIS_Rank"]


def test_edge_exact_ties_share_rank_and_next_rank_skips():
    r = topsis(_dm([[1, 2], [1, 2], [3, 4], [0.5, 9]]), {"a": 1, "b": 1}, B2)
    t = r.loc[["A", "B"], "TOPSIS_Rank"]
    assert t.nunique() == 1
    # rank method="min": the tied pair shares the lowest rank of its block and the next rank is skipped
    assert sorted(r.TOPSIS_Rank) in ([1, 1, 3, 4], [1, 2, 2, 4], [1, 2, 3, 3]), sorted(r.TOPSIS_Rank)


def test_edge_tie_order_is_deterministic_and_input_ordered():
    idx = [f"M{i:04d}" for i in range(1000)][::-1]
    d = pd.DataFrame({"a": 2.0, "b": 2.0}, index=idx)
    r1, r2 = topsis(d, {"a": 1, "b": 1}, B2), topsis(d, {"a": 1, "b": 1}, B2)
    assert list(r1.index) == list(r2.index) == idx        # tied rows keep input order, repeatably
    assert (r1.TOPSIS_Rank == 1).all()


def test_known_limitation_closeness_rounded_to_6_decimals_acts_as_tie_tolerance():
    """Closeness is rounded to 6 d.p. BEFORE ranking, so differences below ~5e-7 are ties by construction."""
    r = topsis(_dm([[1, 2], [1 + 1e-7, 2], [3, 4]]), {"a": 1, "b": 1}, B2)
    assert r.loc["A", "TOPSIS_Rank"] == r.loc["B", "TOPSIS_Rank"]


# =============================== TOPSIS: invalid input ===============================
def test_invalid_topsis_inputs_raise_value_error():
    ok_w = {"a": 1, "b": 1}
    good = _dm([[1, 2], [3, 4]])
    assert _raises(lambda: topsis(pd.DataFrame(columns=["a", "b"]), ok_w, B2))          # no alternatives
    assert _raises(lambda: topsis(pd.DataFrame(index=["A"]), ok_w, B2))                 # no criteria
    assert _raises(lambda: topsis(_dm([[1, 2], [np.nan, 4]]), ok_w, B2))                # NaN value
    assert _raises(lambda: topsis(_dm([[1, 2], [np.inf, 4]]), ok_w, B2))                # inf value
    assert _raises(lambda: topsis(good, {"a": 0, "b": 0}, B2))                          # zero-sum weights
    assert _raises(lambda: topsis(good, {"a": -1, "b": 2}, B2))                         # negative weight
    assert _raises(lambda: topsis(good, {"a": np.nan, "b": 1}, B2))                     # NaN weight
    assert _raises(lambda: topsis(good, {"a": 1}, B2))                                  # weight missing
    assert _raises(lambda: topsis(good, ok_w, {"a": True}))                             # benefit flag missing


def test_negative_decision_values_are_still_accepted():
    """Risk-aware ranking can pass negative lower bounds; they must not be rejected."""
    r = topsis(_dm([[-1, 2], [3, 4]]), {"a": 1, "b": 1}, B2)
    assert len(r) == 2


def test_zero_weight_criterion_is_allowed_and_ignored():
    r0 = topsis(_dm([[2, 1], [3, 4], [6, 8]]), {"a": 1, "b": 0}, B2)
    assert list(r0.index)[0] == "C"        # only criterion a matters (benefit): largest a wins


# =============================== AHP ===============================
def test_hand_ahp_perfectly_consistent_matrix_recovers_weights_exactly():
    w = np.array([0.5, 0.3, 0.2])
    res = ahp_weights_from_pairwise(np.outer(w, 1 / w), list("abc"))
    assert np.allclose([res["weights"][k] for k in "abc"], w, atol=1e-12)
    assert abs(res["lambda_max"] - 3.0) < 1e-9 and abs(res["consistency_ratio"]) < 1e-9 and res["consistent"]


def test_hand_ahp_saaty_3x3_against_principal_eigenvector():
    """A = [[1,3,5],[1/3,1,3],[1/5,1/3,1]]. numpy.linalg.eig (oracle): w=(0.6370, 0.2583, 0.1047), lambda_max=3.0385,
    CI=0.0193, CR=0.0193/0.58=0.0332. The project uses column-normalisation + row mean (an approximation)."""
    A = [[1, 3, 5], [1 / 3, 1, 3], [1 / 5, 1 / 3, 1]]
    res = ahp_weights_from_pairwise(A, list("abc"))
    ev, vec = np.linalg.eig(np.array(A)); i = ev.real.argmax()
    w = np.abs(vec[:, i].real); w /= w.sum()
    got = np.array([res["weights"][k] for k in "abc"])
    assert np.abs(got - w).max() < 0.01                                   # observed 0.0037
    assert abs(res["lambda_max"] - ev[i].real) < 0.005
    cr_true = (ev[i].real - 3) / 2 / 0.58
    assert abs(res["consistency_ratio"] - cr_true) < 0.005 and abs(cr_true - 0.0332) < 5e-4
    assert abs(sum(res["weights"].values()) - 1) < 1e-12 and res["consistent"]


def test_known_limitation_ahp_approximation_error_on_inconsistent_matrix():
    """4x4 inconsistent matrix: eig gives w=(0.5536,0.1334,0.2667,0.0464), CR=0.0876; the project's approximation
    gives w=(0.5438,0.1413,0.2657,0.0492), CR=0.0905. The error (<0.012 per weight, ~0.003 in CR) is small but it
    is the same order as the distance to the CR=0.10 threshold for borderline matrices."""
    B = [[1, 5, 3, 7], [1 / 5, 1, 1 / 3, 5], [1 / 3, 3, 1, 6], [1 / 7, 1 / 5, 1 / 6, 1]]
    res = ahp_weights_from_pairwise(B, list("abcd"))
    ev, vec = np.linalg.eig(np.array(B)); i = ev.real.argmax()
    w = np.abs(vec[:, i].real); w /= w.sum()
    got = np.array([res["weights"][k] for k in "abcd"])
    err = np.abs(got - w).max()
    assert 0.005 < err < 0.012, err                       # real, bounded, and non-zero
    assert abs(res["consistency_ratio"] - 0.0905) < 5e-4


def test_ahp_cyclic_matrix_is_flagged_inconsistent():
    C = [[1, 9, 1 / 9], [1 / 9, 1, 9], [9, 1 / 9, 1]]
    res = ahp_weights_from_pairwise(C, list("abc"))
    assert res["consistent"] is False and res["consistency_ratio"] > 1.0


def test_ahp_two_criteria_cr_is_zero_by_definition():
    res = ahp_weights_from_pairwise([[1, 3], [1 / 3, 1]], ["a", "b"])
    assert res["consistency_ratio"] == 0.0 and abs(res["weights"]["a"] - 0.75) < 1e-12


def test_ahp_all_shipped_profiles_valid_and_close_to_eigenvector():
    expected_cr_below = 0.10
    for name, p in APPLICATION_PROFILES.items():
        A = np.array(p["matrix"], float)
        assert np.allclose(np.diag(A), 1) and np.allclose(A * A.T, 1), name          # reciprocal
        w, res = get_profile_weights(name)
        assert list(w) == CRITERIA and abs(sum(w.values()) - 1) < 1e-12 and min(w.values()) > 0, name
        assert res["consistency_ratio"] < expected_cr_below and res["consistent"], name
        assert res["warnings"] == [], name
        ev, vec = np.linalg.eig(A); i = ev.real.argmax()
        ref = np.abs(vec[:, i].real); ref /= ref.sum()
        assert np.abs(np.array(list(w.values())) - ref).max() < 0.005, name          # observed max 0.0030
        assert abs(res["consistency_ratio"] - (ev[i].real - 7) / 6 / 1.32) < 0.002, name


def test_ahp_scale_and_table_warnings():
    res = ahp_weights_from_pairwise([[1, 15], [1 / 15, 1]], ["a", "b"])
    assert any("1-9" in w for w in res["warnings"])
    big = ahp_weights_from_pairwise(np.ones((11, 11)), [f"c{i}" for i in range(11)])
    assert any("Random Index" in w for w in big["warnings"])


def test_invalid_ahp_inputs_raise_value_error():
    names = ["a", "b"]
    assert _raises(lambda: ahp_weights_from_pairwise([[1, 2, 3], [1 / 2, 1, 2]], ["a", "b", "c"]))   # not square
    assert _raises(lambda: ahp_weights_from_pairwise([[1, 3], [1 / 3, 1]], ["a", "b", "c"]))         # size mismatch
    assert _raises(lambda: ahp_weights_from_pairwise([[1, 3], [1, 1]], names))                       # not reciprocal
    assert _raises(lambda: ahp_weights_from_pairwise([[1, 0], [0, 1]], names))                       # zero
    assert _raises(lambda: ahp_weights_from_pairwise([[1, -2], [-0.5, 1]], names))                   # negative
    assert _raises(lambda: ahp_weights_from_pairwise([[1, np.nan], [np.nan, 1]], names))             # NaN
    assert _raises(lambda: ahp_weights_from_pairwise([[2, 3], [1 / 3, 2]], names))                   # diagonal != 1
    assert _raises(lambda: ahp_weights_from_pairwise([[1, 3], [1 / 3, 1]], ["a", "a"]))              # duplicate names


def test_weight_helpers_validate_input():
    assert abs(sum(normalize_weights({"a": 1, "b": 3}).values()) - 1) < 1e-12
    assert _raises(lambda: normalize_weights({"a": 0, "b": 0}))
    assert _raises(lambda: normalize_weights({"a": -1, "b": 3}))
    assert _raises(lambda: normalize_weights({"a": np.nan, "b": 1}))
    w = weights_from_ranks(["a", "b", "c"], {"a": 1, "b": 2, "c": 3})          # rank-sum: 3,2,1 -> /6
    assert np.allclose([w["a"], w["b"], w["c"]], [0.5, 1 / 3, 1 / 6])
    assert _raises(lambda: weights_from_ranks(["a", "b"], {"a": 1}))           # missing
    assert _raises(lambda: weights_from_ranks(["a", "b"], {"a": 0, "b": 1}))   # rank 0
    assert _raises(lambda: weights_from_ranks(["a", "b"], {"a": 1, "b": 3}))   # rank > n
    assert _raises(lambda: weights_from_ranks(["a", "b"], {"a": 1.5, "b": 2}))  # fractional rank
    assert _raises(lambda: weights_from_ranks(["a", "b"], {"a": 1, "b": 1.0000001}))
    w2 = weights_from_ranks(["a", "b"], {"a": 1.0, "b": 2.0})                  # whole-valued floats are fine
    assert np.allclose([w2["a"], w2["b"]], [2 / 3, 1 / 3])


def test_invalid_weight_sum_overflow_is_rejected():
    """Each weight is finite but their sum overflows to inf -> previously produced NaN weights silently."""
    big = {"a": 1e308, "b": 1e308}
    assert _raises(lambda: topsis(_dm([[1, 2], [3, 4]]), big, B2))
    assert _raises(lambda: normalize_weights(big))
    # large-but-summable weights are still fine
    assert len(topsis(_dm([[1, 2], [3, 4]]), {"a": 1e300, "b": 1e300}, B2)) == 2


# =============================== Engine (feasibility + shortlist) ===============================
DF = load_materials()
W_AUTO, _ = get_profile_weights("Automotive")
W_GEN, _ = get_profile_weights("General Engineering")


def test_engine_impossible_constraints_return_message_not_exception():
    for kw in (dict(min_tensile=10_000), dict(max_cost=0.0), dict(max_density=0.1),
               dict(min_temp_capability=99_999), dict(min_tensile=300, max_density=1.0)):
        ranked, dm, err = recommend_materials_ahp_topsis(W_AUTO, df=DF, **kw)
        assert ranked is None and dm is None and err == "No materials satisfy the given constraints."


def test_engine_hard_constraints_hold_for_every_displayed_row():
    kw = dict(min_tensile=300, min_yield=200, max_density=5.0, max_cost=15.0, min_temp_capability=0)
    ranked, dm, err = recommend_materials_ahp_topsis(W_GEN, df=DF, top_n=20, **kw)
    assert err is None
    sub = DF.set_index("Material_ID").loc[ranked.index]
    assert (sub.Tensile_Strength_MPa >= 300).all() and (sub.Yield_Strength_MPa >= 200).all()
    assert (sub.Density_g_cm3 <= 5.0).all() and (sub.Cost_USD_per_kg <= 15.0).all()


def test_engine_shortlist_has_unique_grades_and_respects_top_n():
    ranked, dm, err = recommend_materials_ahp_topsis(W_GEN, df=DF, top_n=24)
    assert ranked.Material_Name.is_unique and len(ranked) == 24
    ranked5, _, _ = recommend_materials_ahp_topsis(W_GEN, df=DF, top_n=5)
    assert list(ranked5.index) == list(ranked.index[:5])
    r0, _, _ = recommend_materials_ahp_topsis(W_GEN, df=DF, top_n=0)
    assert len(r0) == 0
    assert _raises(lambda: recommend_materials_ahp_topsis(W_GEN, df=DF, top_n=-1))


def test_engine_matches_independent_topsis_on_feasible_pool():
    kw = dict(min_yield=200)
    ranked, dm, _ = recommend_materials_ahp_topsis(W_AUTO, df=DF, top_n=24, **kw)
    ref = topsis(dm, W_AUTO, BENEFIT_FLAGS)
    names = DF.set_index("Material_ID").loc[ref.index, "Material_Name"]
    expected = list(ref.index[(~names.duplicated()).to_numpy()])[:24]
    assert list(ranked.index) == expected


def test_engine_single_feasible_specimen():
    top = float(DF.Tensile_Strength_MPa.max())
    ranked, dm, err = recommend_materials_ahp_topsis(W_AUTO, df=DF, min_tensile=top)
    assert err is None and len(dm) == len(ranked) == 1
    assert ranked.iloc[0].TOPSIS_Rank == 1 and ranked.iloc[0].Closeness_Coefficient == 0.0   # undefined closeness (see above)


def test_engine_weights_missing_criterion_raises():
    assert _raises(lambda: recommend_materials_ahp_topsis({k: v for k, v in W_AUTO.items() if k != "Density_g_cm3"}, df=DF))


# =============================== Specimen-level ranking: documented limitations ===============================
def test_data_fact_unequal_rows_per_grade():
    n = DF.groupby("Material_Name").size()
    assert len(n) == 24 and int(n.min()) == 31 and int(n.max()) == 54


def test_known_limitation_partially_feasible_grades_are_listed_by_best_specimen():
    """Hard constraints are applied per specimen and any one passing specimen makes a grade 'feasible'.
    tensile>=300, yield>=200, density<=5, cost<=15: Aluminum 6061 (6% of its rows pass) and SiC (2%) are listed.
    The proposal in PHASE1_REPORT replaces this with an explicit grade-level feasibility fraction."""
    kw = dict(min_tensile=300, min_yield=200, max_density=5.0, max_cost=15.0)
    ranked, _, _ = recommend_materials_ahp_topsis(W_GEN, df=DF, top_n=10, **kw)
    names = list(ranked.Material_Name)
    assert "Aluminum 6061" in names and "Silicon Carbide (SiC)" in names
    f = DF[(DF.Tensile_Strength_MPa >= 300) & (DF.Yield_Strength_MPa >= 200) &
           (DF.Density_g_cm3 <= 5.0) & (DF.Cost_USD_per_kg <= 15.0)]
    frac = f.groupby("Material_Name").size() / DF.groupby("Material_Name").size()
    assert abs(frac["Aluminum 6061"] - 0.06) < 0.005 and abs(frac["Silicon Carbide (SiC)"] - 0.02) < 0.005


def test_known_limitation_displayed_rank_is_specimen_pool_rank_not_shortlist_position():
    kw = dict(min_tensile=300, min_yield=200, max_density=5.0, max_cost=15.0)
    ranked, _, _ = recommend_materials_ahp_topsis(W_GEN, df=DF, top_n=10, **kw)
    assert list(ranked.TOPSIS_Rank)[0] == 1 and max(ranked.TOPSIS_Rank) > len(ranked)   # e.g. 1, 42, 43, 64, 107


def test_known_limitation_best_specimen_selection_differs_from_grade_mean_ranking():
    """With no constraints, the grade shortlist built from each grade's best specimen differs from a TOPSIS on the
    24 grade means in the top-1 pick for some profiles (observed: General Engineering, Biomedical, Marine)."""
    diffs = {}
    for prof in ("General Engineering", "Biomedical", "Marine"):
        w, _ = get_profile_weights(prof)
        cur, _, _ = recommend_materials_ahp_topsis(w, df=DF, top_n=24)
        gm = topsis(DF.groupby("Material_Name")[CRITERIA].mean(), w, BENEFIT_FLAGS)
        diffs[prof] = (cur.iloc[0].Material_Name, gm.index[0])
    assert all(a != b for a, b in diffs.values()), diffs


# =============================== Protected data ===============================
def test_dataset_unchanged():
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
