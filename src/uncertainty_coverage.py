"""
Phase 2 - EMPIRICAL coverage of the RandomForest tree-percentile prediction interval
(src/uncertainty.py: 5th-95th percentile across trees, nominal 90%).

Measures, on out-of-fold rows only, the fraction of true values that fall inside the band:
  * random_6fold  : row-wise random 6-fold (the leakage-prone protocol)
  * grouped_6fold : grade-wise 6-fold (unseen grades)
Same RF hyper-parameters and train-only preprocessing as Phase 1. Measurement only: nothing is
tuned or recalibrated. Writes outputs/grouped_validation/uncertainty_coverage.json.

Run from project root: python src/uncertainty_coverage.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess_grouped import (GROUP_COL, TARGET_COLS, fit_preprocessor, grouped_splits,  # noqa: E402
                                load_raw, row_splits)
from validate_grouped import make_model, SEEDS, N_FOLDS  # noqa: E402

OUT = Path("outputs/grouped_validation/uncertainty_coverage.json")
LO, HI = 5, 95


def tree_band(multi_rf, X):
    lows, highs, means = [], [], []
    for est in multi_rf.estimators_:
        tp = np.stack([t.predict(X) for t in est.estimators_], axis=0)
        lows.append(np.percentile(tp, LO, axis=0)); highs.append(np.percentile(tp, HI, axis=0))
        means.append(tp.mean(axis=0))
    return np.array(lows).T, np.array(highs).T, np.array(means).T


def run(df, splitter, seeds):
    y = df[TARGET_COLS].values
    per_seed = []
    for s in seeds:
        lo = np.full(y.shape, np.nan); hi = lo.copy()
        for tr, te, _ in splitter(s):
            prep = fit_preprocessor(df.iloc[tr])
            m = make_model("RandomForest").fit(prep.transform(df.iloc[tr]), y[tr])
            l, h, _ = tree_band(m, prep.transform(df.iloc[te]))
            lo[te], hi[te] = l, h
        assert not np.isnan(lo).any()
        inside = (y >= lo) & (y <= hi)
        per_seed.append({"coverage": inside.mean(axis=0).tolist(),
                         "mean_width": (hi - lo).mean(axis=0).tolist()})
    cov = np.array([p["coverage"] for p in per_seed]); wid = np.array([p["mean_width"] for p in per_seed])
    return {t: {"coverage_mean": float(cov[:, i].mean()), "coverage_std": float(cov[:, i].std()),
                "mean_interval_width": float(wid[:, i].mean())} for i, t in enumerate(TARGET_COLS)}


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    df = load_raw()
    seeds = SEEDS[:3]  # 3 repeats are enough for a coverage estimate; RF only
    res = {"nominal_coverage": (HI - LO) / 100, "interval": f"{LO}th-{HI}th percentile across RF trees",
           "seeds": seeds, "n_folds": N_FOLDS,
           "random_6fold": run(df, lambda s: row_splits(df, N_FOLDS, s), seeds),
           "grouped_6fold": run(df, lambda s: grouped_splits(df, N_FOLDS, s), seeds),
           "note": "Measurement only (synthetic data). The interval is NOT calibrated or conformal."}
    OUT.write_text(json.dumps(res, indent=2))
    for arm in ("random_6fold", "grouped_6fold"):
        print(arm, {t.split("_")[0]: round(v["coverage_mean"], 3) for t, v in res[arm].items()})
