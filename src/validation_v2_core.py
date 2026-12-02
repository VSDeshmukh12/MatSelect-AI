"""
v2 validation core: leakage-safe grouped validation, nested tuning, grade-grouped conformal intervals.

NEW module (nothing original is modified).  Used by run_validation_v2.py, build_models_v2.py and the tests.

Protocols (every one keeps whole groups together; preprocessing + models are fit on TRAIN rows only):
  random_6fold          row-wise KFold            comparison arm only; leaks grades across train/test
  grade_6fold           6 folds x 4 grades        group = Material_Name  (primary; repeated over seeds)
  grade_LOGO            leave-one-grade-out       24 folds
  category_LOCO_nocat   leave-one-category-out    6 folds; the Material_Category feature is REMOVED
                                                  (a held-out category cannot be an input feature)
  category_LOCO_unkcat  leave-one-category-out    6 folds; Material_Category kept but every held-out row
                                                  gets the 'unknown' code -1 (what the original pipeline does)

Nested tuning (family names ending in "_tuned"): inside every OUTER training set a hyper-parameter grid is
scored by an INNER grouped CV that mimics the outer protocol (inner folds = unseen grades for grade_6fold,
unseen categories for LOCO).  The outer held-out groups never influence the choice, so the outer scores are an
honest estimate of "tune + fit + predict an unseen group".

Conformal intervals: the inner out-of-fold residuals of the CHOSEN configuration (each training row predicted by
a model that never saw its grade / category) give a split-/cross-conformal absolute-residual quantile per target.
The interval pred +/- q is then evaluated on the outer held-out groups.  The guarantee is for exchangeable rows;
rows of one grade are NOT exchangeable with other grades, so measured coverage on held-out grades is reported
instead of assumed.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess_grouped import (GROUP_COL, TARGET_COLS, assert_no_group_overlap,  # noqa: E402
                                fit_preprocessor, grouped_partitions, grouped_splits)

CAT_COL = "Material_Category"
ALPHA = 0.10                      # nominal 90 % intervals (same nominal level as the original RF tree band)
R2_CLIP = -1.0                    # selection score clips each target's R2 at -1 so one blown-up target cannot decide
INNER_GRADE_FOLDS = 4

PROTOCOLS = {
    "random_6fold": {"use_category": True, "level": None, "label": "Random row-wise 6-fold (leakage-prone comparison)"},
    "grade_6fold": {"use_category": True, "level": "grade", "label": "Grade-wise 6-fold (unseen grades)"},
    "grade_LOGO": {"use_category": True, "level": "grade", "label": "Grade-wise leave-one-grade-out"},
    "category_LOCO_nocat": {"use_category": False, "level": "category",
                            "label": "Leave-category-out (category feature removed)"},
    "category_LOCO_unkcat": {"use_category": True, "level": "category",
                             "label": "Leave-category-out (held-out category coded 'unknown')"},
}

# ----------------------------------------------------------------------------------------------------------
# model families.  The first entry of every grid is the ORIGINAL (project) configuration where one exists.
# ----------------------------------------------------------------------------------------------------------
RF_GRID = [dict(max_depth=14, min_samples_leaf=1, max_features=1.0),          # original (train_models.py)
           dict(max_depth=8, min_samples_leaf=3, max_features=1.0),
           dict(max_depth=6, min_samples_leaf=5, max_features=1.0),
           dict(max_depth=8, min_samples_leaf=3, max_features=0.5),
           dict(max_depth=6, min_samples_leaf=10, max_features=0.5),
           dict(max_depth=4, min_samples_leaf=20, max_features=0.5)]
GB_GRID = [dict(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=1.0, min_samples_leaf=1),  # original
           dict(n_estimators=150, learning_rate=0.05, max_depth=2, subsample=0.8, min_samples_leaf=10),
           dict(n_estimators=200, learning_rate=0.03, max_depth=3, subsample=0.8, min_samples_leaf=10),
           dict(n_estimators=100, learning_rate=0.05, max_depth=2, subsample=1.0, min_samples_leaf=20),
           dict(n_estimators=300, learning_rate=0.02, max_depth=2, subsample=0.7, min_samples_leaf=10)]
ET_GRID = [dict(min_samples_leaf=1, max_features=1.0), dict(min_samples_leaf=3, max_features=1.0),
           dict(min_samples_leaf=5, max_features=0.5), dict(min_samples_leaf=10, max_features=0.5)]
RIDGE_GRID = [dict(alpha=1.0), dict(alpha=0.1), dict(alpha=10.0), dict(alpha=100.0)]
MLPS_GRID = [dict(hidden=(h, h2), alpha=a) for (h, h2) in [(32, 16), (64, 32)] for a in (1e-2, 1e-1, 1.0)]
MLP_ORIG = [dict(hidden=(64, 32), alpha=1e-4)]                               # original (raw targets, 2000 iter)

FAMILIES = {
    # fixed original / default configurations -> point metrics (+ conformal where cheap)
    "RandomForest": dict(base="rf", grid=RF_GRID[:1]),
    "GradientBoosting": dict(base="gb", grid=GB_GRID[:1]),
    "ANN_MLP": dict(base="mlp_orig", grid=MLP_ORIG),
    "ExtraTrees": dict(base="et", grid=ET_GRID[:1]),
    "Ridge": dict(base="ridge", grid=RIDGE_GRID[:1]),
    "MeanBaseline": dict(base="mean", grid=[{}]),
    # nested-tuned versions
    "RandomForest_tuned": dict(base="rf", grid=RF_GRID),
    "GradientBoosting_tuned": dict(base="gb", grid=GB_GRID),
    "ExtraTrees_tuned": dict(base="et", grid=ET_GRID),
    "Ridge_tuned": dict(base="ridge", grid=RIDGE_GRID),
    "ANN_MLP_scaledY_tuned": dict(base="mlp_scaled", grid=MLPS_GRID),
}
DEFAULT_FAMILIES = ["RandomForest", "GradientBoosting", "ANN_MLP", "ExtraTrees", "Ridge", "MeanBaseline"]
TUNED_FAMILIES = ["RandomForest_tuned", "GradientBoosting_tuned", "ExtraTrees_tuned", "Ridge_tuned",
                  "ANN_MLP_scaledY_tuned"]
MODEL_FAMILIES_FOR_SELECTION = ["RandomForest_tuned", "GradientBoosting_tuned", "ExtraTrees_tuned",
                                "ANN_MLP_scaledY_tuned"]   # Ridge is a linear reference, MeanBaseline a floor


class MeanModel:
    """Training-mean predictor (sanity floor)."""

    def fit(self, X, y):
        self.mean_ = np.asarray(y).mean(axis=0)
        return self

    def predict(self, X):
        return np.tile(self.mean_, (len(X), 1))


def build_estimator(base, params, seed=42):
    if base == "rf":
        return MultiOutputRegressor(RandomForestRegressor(n_estimators=150, random_state=seed, **params))
    if base == "gb":
        return MultiOutputRegressor(GradientBoostingRegressor(random_state=seed, **params))
    if base == "et":
        return ExtraTreesRegressor(n_estimators=300, random_state=seed, **params)
    if base == "ridge":
        return Ridge(**params)
    if base == "mean":
        return MeanModel()
    if base == "mlp_orig":   # verbatim from src/train_models.py (raw, unscaled targets)
        return MultiOutputRegressor(MLPRegressor(hidden_layer_sizes=params["hidden"], activation="relu",
                                                 solver="adam", alpha=params["alpha"], max_iter=2000,
                                                 random_state=seed))
    if base == "mlp_scaled":  # same MLP, but targets standardised before fitting (a real change: "scaledY")
        return TransformedTargetRegressor(
            regressor=MultiOutputRegressor(MLPRegressor(hidden_layer_sizes=params["hidden"], activation="relu",
                                                        solver="adam", alpha=params["alpha"], max_iter=500,
                                                        random_state=seed)),
            transformer=StandardScaler())
    raise ValueError(base)


# ----------------------------------------------------------------------------------------------------------
# splitting
# ----------------------------------------------------------------------------------------------------------
def category_of_grade(df):
    m = df.groupby(GROUP_COL)[CAT_COL].nunique()
    assert (m == 1).all(), "a grade maps to more than one category"
    return df.groupby(GROUP_COL)[CAT_COL].first().to_dict()


def assert_no_category_overlap(df, tr, te):
    both = set(df.iloc[tr][CAT_COL]) & set(df.iloc[te][CAT_COL])
    if both:
        raise AssertionError(f"Category leakage: {sorted(both)} in both train and test")


def outer_folds(df, protocol, seed):
    """Yield (fold_id, train_idx, test_idx, held_out_label) with the protocol's groups disjoint."""
    if protocol == "random_6fold":
        for i, (tr, te) in enumerate(KFold(6, shuffle=True, random_state=seed).split(df)):
            yield i, tr, te, "random rows"
    elif protocol == "grade_6fold":
        for i, (tr, te, held) in enumerate(grouped_splits(df, 6, seed)):
            yield i, tr, te, "; ".join(map(str, held))
    elif protocol == "grade_LOGO":
        for i, (tr, te, held) in enumerate(grouped_splits(df, df[GROUP_COL].nunique(), seed)):
            yield i, tr, te, "; ".join(map(str, held))
    elif protocol in ("category_LOCO_nocat", "category_LOCO_unkcat"):
        for i, c in enumerate(sorted(df[CAT_COL].unique())):
            te = np.where(df[CAT_COL].values == c)[0]
            tr = np.where(df[CAT_COL].values != c)[0]
            assert_no_group_overlap(df, tr, te)
            assert_no_category_overlap(df, tr, te)
            yield i, tr, te, str(c)
    else:
        raise ValueError(protocol)


def inner_folds(df_train, level, seed):
    """Inner CV folds on a TRAINING subset, mimicking the outer protocol. Returns [(tr_pos, te_pos)] positions."""
    if level == "grade":
        parts = grouped_partitions(df_train[GROUP_COL], min(INNER_GRADE_FOLDS, df_train[GROUP_COL].nunique()), seed)
        col = GROUP_COL
    elif level == "category":
        parts = [np.array([c]) for c in sorted(df_train[CAT_COL].unique())]
        col = CAT_COL
    else:
        raise ValueError(level)
    out = []
    for held in parts:
        te_mask = df_train[col].isin(held).values
        tr, te = np.where(~te_mask)[0], np.where(te_mask)[0]
        assert_no_group_overlap(df_train, tr, te)
        if level == "category":
            assert_no_category_overlap(df_train, tr, te)
        out.append((tr, te))
    return out


# ----------------------------------------------------------------------------------------------------------
# features / fitting
# ----------------------------------------------------------------------------------------------------------
def features(prep, frame, use_category):
    X = prep.transform(frame)             # encoders/scaler were fit on TRAIN rows only
    return X if use_category else X[:, 1:]  # column 0 is Material_Category


def fit_predict(df_tr, df_te_list, base, params, use_category, seed=42):
    prep = fit_preprocessor(df_tr)
    Xtr = features(prep, df_tr, use_category)
    y = df_tr[TARGET_COLS].values
    est = build_estimator(base, params, seed).fit(Xtr, y)
    return est, prep, [est.predict(features(prep, d, use_category)) for d in df_te_list]


def r2_cols(y, p):
    ss_res = ((y - p) ** 2).sum(axis=0)
    ss_tot = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    return 1.0 - ss_res / np.where(ss_tot == 0, np.nan, ss_tot)


def selection_score(y, p):
    return float(np.mean(np.clip(r2_cols(y, p), R2_CLIP, None)))


def conformal_q(abs_res, alpha=ALPHA):
    """Finite-sample split-conformal quantile per column of |residuals| (n x T)."""
    n = abs_res.shape[0]
    k = min(math.ceil((n + 1) * (1 - alpha)), n)
    return np.sort(abs_res, axis=0)[k - 1]


def tree_band(est, X, lo=5, hi=95):
    """Original RF tree-percentile band (5-95) for a MultiOutput RandomForest."""
    lows, highs = [], []
    for e in est.estimators_:
        tp = np.stack([t.predict(X) for t in e.estimators_], axis=0)
        lows.append(np.percentile(tp, lo, axis=0))
        highs.append(np.percentile(tp, hi, axis=0))
    return np.array(lows).T, np.array(highs).T


def select_and_fit(df_tr, family, level, use_category, seed, want_conformal, want_band=False, df_te=None):
    """Inside ONE training set: (optionally) tune by inner grouped CV, refit on all of df_tr, predict df_te.
    Returns dict with predictions, chosen params, inner scores and conformal quantiles."""
    spec = FAMILIES[family]
    base, grid = spec["base"], spec["grid"]
    need_inner = len(grid) > 1 or want_conformal
    scores, oof_by_cfg = [], []
    if need_inner:
        folds = inner_folds(df_tr, level, seed + 1000)
        y_tr = df_tr[TARGET_COLS].values
        for params in grid:
            oof = np.full(y_tr.shape, np.nan)
            for itr, ite in folds:
                _, _, (pred,) = fit_predict(df_tr.iloc[itr], [df_tr.iloc[ite]], base, params, use_category, seed)
                oof[ite] = pred
            assert not np.isnan(oof).any()
            scores.append(selection_score(y_tr, oof))
            oof_by_cfg.append(oof)
            if len(grid) == 1:
                break
        best = int(np.argmax(scores))          # ties -> first entry (the original configuration)
    else:
        best = 0
    params = grid[best]
    est, prep, (pred,) = fit_predict(df_tr, [df_te], base, params, use_category, seed)
    out = {"pred": pred, "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()},
           "best_index": best, "inner_scores": [float(s) for s in scores], "n_train": len(df_tr)}
    if want_conformal:
        res = np.abs(df_tr[TARGET_COLS].values - oof_by_cfg[best])
        q = conformal_q(res)
        out["q"] = q
        out["lo"], out["hi"] = pred - q, pred + q
    if want_band and base == "rf":
        out["band_lo"], out["band_hi"] = tree_band(est, features(prep, df_te, use_category))
    return out


def run_outer_fold(df, protocol, family, seed, fold_id, tr, te, want_conformal, want_band):
    """One outer fold -> result dict (pure function of its arguments; cached by the runner)."""
    cfg = PROTOCOLS[protocol]
    res = select_and_fit(df.iloc[tr], family, cfg["level"], cfg["use_category"], seed, want_conformal,
                         want_band, df.iloc[te])
    res.update({"fold": fold_id, "te": te, "protocol": protocol, "family": family, "seed": seed})
    return res


# ----------------------------------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------------------------------
def point_metrics(y, p):
    err = p - y
    return {t: {"R2": float(r2_cols(y, p)[i]), "MAE": float(np.abs(err[:, i]).mean()),
                "RMSE": float(np.sqrt((err[:, i] ** 2).mean()))} for i, t in enumerate(TARGET_COLS)}


def grade_bootstrap_indices(groups, B, seed=0):
    """Cluster bootstrap: resample WHOLE grades with replacement. Returns list of row-index arrays."""
    rng = np.random.RandomState(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    out = []
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        out.append(np.concatenate([idx_by[g] for g in pick]))
    return out


def bootstrap_r2(y, p, boot_idx):
    arr = np.array([r2_cols(y[i], p[i]) for i in boot_idx])      # B x T
    return arr


def coverage_summary(y, lo, hi, groups, cats):
    inside = (y >= lo) & (y <= hi)
    res = {"coverage": inside.mean(axis=0).tolist(), "mean_width": (hi - lo).mean(axis=0).tolist(),
           "width_over_target_sd": ((hi - lo).mean(axis=0) / y.std(axis=0)).tolist()}
    g = pd.DataFrame(inside, columns=TARGET_COLS)
    g["g"], g["c"] = groups, cats
    per_grade = g.groupby("g")[TARGET_COLS].mean()
    per_cat = g.groupby("c")[TARGET_COLS].mean()
    res["per_grade_coverage_min"] = per_grade.min().tolist()
    res["per_grade_coverage_median"] = per_grade.median().tolist()
    res["share_grades_cov_ge_0.8"] = (per_grade >= 0.8).mean().tolist()
    res["per_category_coverage"] = {c: per_cat.loc[c].tolist() for c in per_cat.index}
    return res
