"""
Leakage-safety and correctness tests for src/validation_v2_core.py and the v2 validation outputs.
Run from the project root:  python tests/test_v2_validation.py      (also works with pytest)

Part A (always runs, fast): split disjointness, train-only fitting, nested tuning cannot see outer held-out data,
conformal quantile arithmetic.
Part B (runs when outputs/v2_validation/validation_summary.json exists): invariants of the reported results.
"""
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import validation_v2_core as core  # noqa: E402
from preprocess_grouped import GROUP_COL, TARGET_COLS, fit_preprocessor, load_raw  # noqa: E402

DF = load_raw(str(ROOT / "data" / "materials_dataset.csv"))
SUMMARY = ROOT / "outputs" / "v2_validation" / "validation_summary.json"


# ------------------------------------------------------------------ Part A
def test_outer_folds_cover_each_row_once_and_keep_groups_disjoint():
    for proto in core.PROTOCOLS:
        seen = np.zeros(len(DF), int)
        for fold, tr, te, _ in core.outer_folds(DF, proto, 42):
            seen[te] += 1
            assert not (set(tr) & set(te))
            if proto != "random_6fold":
                assert not (set(DF.iloc[tr][GROUP_COL]) & set(DF.iloc[te][GROUP_COL])), proto
            if proto.startswith("category_LOCO"):
                assert not (set(DF.iloc[tr]["Material_Category"]) & set(DF.iloc[te]["Material_Category"])), proto
        assert (seen == 1).all(), proto


def test_random_protocol_is_documented_as_leaky():
    leaks = 0
    for _, tr, te, _ in core.outer_folds(DF, "random_6fold", 42):
        leaks += len(set(DF.iloc[tr][GROUP_COL]) & set(DF.iloc[te][GROUP_COL]))
    assert leaks > 0   # the comparison arm really does share grades across train/test


def test_loco_has_one_fold_per_category_and_no_category_feature_column():
    folds = list(core.outer_folds(DF, "category_LOCO_nocat", 42))
    assert len(folds) == DF["Material_Category"].nunique() == 6
    prep = fit_preprocessor(DF.iloc[folds[0][1]])
    assert core.features(prep, DF.iloc[:5], False).shape[1] == core.features(prep, DF.iloc[:5], True).shape[1] - 1


def test_inner_folds_are_disjoint_and_inside_training_set():
    for proto in ("grade_6fold", "category_LOCO_nocat"):
        _, tr, te, _ = next(core.outer_folds(DF, proto, 42))
        d = DF.iloc[tr]
        level = core.PROTOCOLS[proto]["level"]
        for itr, ite in core.inner_folds(d, level, 1042):
            assert not (set(d.iloc[itr][GROUP_COL]) & set(d.iloc[ite][GROUP_COL]))
            if level == "category":
                assert not (set(d.iloc[itr]["Material_Category"]) & set(d.iloc[ite]["Material_Category"]))
        # the outer held-out grades never appear in any inner fold
        assert not (set(d[GROUP_COL]) & set(DF.iloc[te][GROUP_COL]))


def test_preprocessing_fit_on_train_rows_only():
    _, tr, te, _ = next(core.outer_folds(DF, "grade_6fold", 42))
    prep = fit_preprocessor(DF.iloc[tr])
    tmp = DF.iloc[tr][core.FEATURE_COLS if hasattr(core, "FEATURE_COLS") else prep.feature_cols].copy()
    for col, enc in prep.encoders.items():
        tmp[col] = enc.transform(tmp[[col]]).ravel()
    assert np.allclose(prep.scaler.mean_, tmp.mean().values)


def test_corrupting_heldout_rows_does_not_change_the_fit():
    """Ridge is deterministic: predictions for the held-out rows must be identical when the held-out TARGETS are
    scrambled, and the TRAIN-fitted scaler must not move when held-out FEATURES are scrambled."""
    _, tr, te, _ = next(core.outer_folds(DF, "grade_6fold", 42))
    base = core.fit_predict(DF.iloc[tr], [DF.iloc[te]], "ridge", {"alpha": 1.0}, True)[2][0]
    d2 = DF.copy()
    d2.loc[d2.index[te], TARGET_COLS] = 1e9
    d2.loc[d2.index[te], "Density_g_cm3"] *= 1.0   # features untouched
    again = core.fit_predict(d2.iloc[tr], [d2.iloc[te]], "ridge", {"alpha": 1.0}, True)[2][0]
    assert np.allclose(base, again)
    d3 = DF.copy()
    d3.loc[d3.index[te], "Cost_USD_per_kg"] = 1e6
    p1, p3 = fit_preprocessor(DF.iloc[tr]), fit_preprocessor(d3.iloc[tr])
    assert np.allclose(p1.scaler.mean_, p3.scaler.mean_)


def test_nested_tuning_cannot_see_outer_heldout_data():
    """select_and_fit receives only the outer TRAIN rows; scrambling the held-out rows (features AND targets of the
    outer test grades inside the full frame) must not change the chosen hyper-parameters, inner scores, quantile
    or the model fit (only the predictions for the scrambled rows)."""
    _, tr, te, _ = next(core.outer_folds(DF, "grade_6fold", 42))
    a = core.run_outer_fold(DF, "grade_6fold", "Ridge_tuned", 42, 0, tr, te, True, False)
    d2 = DF.copy()
    d2.loc[d2.index[te], TARGET_COLS] = 1e9
    d2.loc[d2.index[te], "Density_g_cm3"] += 5.0
    b = core.run_outer_fold(d2, "grade_6fold", "Ridge_tuned", 42, 0, tr, te, True, False)
    assert a["params"] == b["params"] and a["inner_scores"] == b["inner_scores"]
    assert np.allclose(a["q"], b["q"])


def test_tuned_grid_contains_original_configuration_first():
    assert core.RF_GRID[0] == dict(max_depth=14, min_samples_leaf=1, max_features=1.0)
    assert core.GB_GRID[0] == dict(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=1.0, min_samples_leaf=1)


def test_original_hyperparameters_match_project_defaults():
    rf = core.build_estimator("rf", core.RF_GRID[0]).estimator
    assert rf.n_estimators == 150 and rf.max_depth == 14 and rf.random_state == 42
    gb = core.build_estimator("gb", core.GB_GRID[0]).estimator
    assert (gb.n_estimators, gb.learning_rate, gb.max_depth, gb.random_state) == (300, 0.05, 3, 42)
    mlp = core.build_estimator("mlp_orig", core.MLP_ORIG[0]).estimator
    assert mlp.hidden_layer_sizes == (64, 32) and mlp.max_iter == 2000 and mlp.random_state == 42


def test_conformal_quantile_arithmetic():
    res = np.arange(1, 10, dtype=float).reshape(-1, 1)          # n = 9
    assert core.conformal_q(res, 0.1)[0] == 9.0                 # ceil(10 * 0.9) = 9 -> 9th smallest
    res = np.arange(1, 100, dtype=float).reshape(-1, 1)         # n = 99
    assert core.conformal_q(res, 0.1)[0] == 90.0                # ceil(100 * 0.9) = 90


def test_conformal_coverage_on_exchangeable_data_is_near_nominal():
    rng = np.random.RandomState(0)
    cal, test = np.abs(rng.randn(500, 1)), np.abs(rng.randn(20000, 1))
    q = core.conformal_q(cal, 0.1)
    cov = (test <= q).mean()
    assert 0.88 <= cov <= 0.92


def test_selection_score_clips_blown_up_targets():
    y = np.random.RandomState(0).randn(50, 5)
    p = y.copy()
    p[:, 4] = 1e6                                               # one catastrophic target
    assert core.selection_score(y, p) >= (4 * 1.0 + core.R2_CLIP) / 5 - 1e-9


# ------------------------------------------------------------------ Part B (needs the full run)
def _summary():
    return json.loads(SUMMARY.read_text()) if SUMMARY.exists() else None


def test_summary_invariants():
    s = _summary()
    if s is None:
        print("  (validation_summary.json not present; Part B skipped)")
        return
    assert s["env"]["dataset_sha256"] == hashlib.sha256((ROOT / "data/materials_dataset.csv").read_bytes()).hexdigest()
    need = {"grade_6fold", "grade_LOGO", "category_LOCO_nocat", "category_LOCO_unkcat", "random_6fold"}
    assert need <= set(s["protocols"]), set(s["protocols"])
    for proto, pv in s["protocols"].items():
        for fam, r in pv["results"].items():
            for t in TARGET_COLS:
                m = r["summary"][t]
                assert m["R2"]["mean"] <= 1.0 + 1e-9 and m["MAE"]["mean"] >= 0 and m["RMSE"]["mean"] >= m["MAE"]["mean"] - 1e-9
                lo, hi = r["ci_R2_seed0"][t]
                assert lo <= hi
            if "conformal_90" in r:
                for c in r["conformal_90"]["coverage_mean"]:
                    assert 0.0 <= c <= 1.0
            if "rf_tree_band_5_95" in r:
                for c in r["rf_tree_band_5_95"]["coverage_mean"]:
                    assert 0.0 <= c <= 1.0


def test_mean_baseline_has_no_skill_on_grouped_protocols():
    s = _summary()
    if s is None:
        return
    for proto in ("grade_6fold", "grade_LOGO", "category_LOCO_nocat"):
        for t in TARGET_COLS:
            assert s["protocols"][proto]["results"]["MeanBaseline"]["summary"][t]["R2"]["mean"] <= 0.0 + 1e-9


def test_random_split_scores_exceed_grouped_scores_for_original_models():
    """Leakage signature: random row-wise CV is far more optimistic than grade-wise CV for every original model."""
    s = _summary()
    if s is None:
        return
    for fam in ("RandomForest", "GradientBoosting", "ANN_MLP"):
        for t in TARGET_COLS:
            r = s["protocols"]["random_6fold"]["results"][fam]["summary"][t]["R2"]["mean"]
            g = s["protocols"]["grade_6fold"]["results"][fam]["summary"][t]["R2"]["mean"]
            assert r > g + 0.1, (fam, t, r, g)


def test_loco_not_better_than_grade_wise_for_tree_models():
    s = _summary()
    if s is None:
        return
    worse = 0
    total = 0
    for fam in ("RandomForest", "GradientBoosting", "ExtraTrees"):
        for t in TARGET_COLS:
            g = s["protocols"]["grade_6fold"]["results"][fam]["summary"][t]["R2"]["mean"]
            c = s["protocols"]["category_LOCO_nocat"]["results"][fam]["summary"][t]["R2"]["mean"]
            total += 1
            worse += c < g
    assert worse >= total * 0.8, (worse, total)   # holding out a whole class is (almost always) harder


def test_tuned_grid_choice_is_recorded_and_in_grid():
    s = _summary()
    if s is None:
        return
    grids = {"RandomForest_tuned": core.RF_GRID, "GradientBoosting_tuned": core.GB_GRID,
             "ExtraTrees_tuned": core.ET_GRID, "Ridge_tuned": core.RIDGE_GRID}
    for fam, grid in grids.items():
        for ch in s["protocols"]["grade_6fold"]["results"][fam]["chosen_hyperparameters"]:
            assert ch["params"] in grid and 0 <= ch["best_index"] < len(grid)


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
