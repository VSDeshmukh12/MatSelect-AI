"""
Phase 1: grade-wise (grouped) validation of the property-prediction models.

NEW script. Does not modify or import-and-overwrite any original artifact:
reads data/materials_dataset.csv and outputs/model_metrics.json (read-only),
writes ONLY into outputs/grouped_validation/.  No models are saved to models/.

Arms (all use identical features, targets, hyperparameters and metrics):
  grouped_6fold   : 6 folds, 4 grades held out per fold, 5 different random
                    grade->fold assignments (seeds 42..46).  PRIMARY result.
  grouped_LOGO    : leave-one-grade-out (24 folds, 1 grade held out per fold).
  random_6fold    : row-wise random 6-fold, same seeds (comparison arm that
                    isolates the effect of the split on the same harness).
  mean_baseline   : predicts the training-fold mean (sanity floor; R2 <= ~0).

Every fold: encoders + scaler fit on TRAIN rows only, models fit on TRAIN rows
only, held-out rows only transformed/predicted.

Metrics: R2, MAE, RMSE for each of the 5 targets, computed on pooled
out-of-fold predictions (every row predicted exactly once by a model that
never saw its grade), plus fold-level mean/std.

Run from project root:  python src/validate_grouped.py [--quick]
"""
import argparse
import hashlib
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess_grouped import (GROUP_COL, TARGET_COLS, fit_preprocessor,  # noqa: E402
                                grouped_splits, load_raw, row_splits)

OUT = Path("outputs/grouped_validation")
SEEDS = [42, 43, 44, 45, 46]
N_FOLDS = 6
MODEL_NAMES = ["RandomForest", "GradientBoosting", "ANN_MLP"]


def make_model(name):
    """Hyperparameters copied verbatim from src/train_models.py."""
    if name == "RandomForest":
        return MultiOutputRegressor(RandomForestRegressor(n_estimators=150, max_depth=14, random_state=42))
    if name == "GradientBoosting":
        return MultiOutputRegressor(GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42))
    if name == "ANN_MLP":
        return MultiOutputRegressor(MLPRegressor(
            hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
            max_iter=2000, random_state=42))
    raise ValueError(name)


def metrics(y_true: np.ndarray, y_pred: np.ndarray):
    out = {}
    for i, t in enumerate(TARGET_COLS):
        out[t] = {
            "R2": float(r2_score(y_true[:, i], y_pred[:, i])),
            "MAE": float(mean_absolute_error(y_true[:, i], y_pred[:, i])),
            "RMSE": float(np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i]))),
        }
    return out


def run_fold(df, tr, te, model_name):
    """Fit preprocessing + model on TRAIN only; predict held-out rows."""
    train_df, test_df = df.iloc[tr], df.iloc[te]
    prep = fit_preprocessor(train_df)             # encoders + scaler: train only
    Xtr = prep.transform(train_df)
    Xte = prep.transform(test_df)                 # transform only
    ytr = train_df[TARGET_COLS].values
    if model_name == "mean_baseline":
        pred = np.tile(ytr.mean(axis=0), (len(te), 1))
    else:
        m = make_model(model_name).fit(Xtr, ytr)
        pred = m.predict(Xte)
    return te, pred, prep.n_unseen_


def run_arm(df, splitter, seeds, model_name, n_jobs):
    """Returns per-repeat pooled OOF predictions and fold-level metrics."""
    y = df[TARGET_COLS].values
    repeats = []
    for seed in seeds:
        folds = list(splitter(seed))
        res = Parallel(n_jobs=n_jobs)(delayed(run_fold)(df, tr, te, model_name) for tr, te, _ in folds)
        oof = np.full(y.shape, np.nan)
        fold_metrics, unseen = [], 0
        for (te, pred, n_un), (_, _, held) in zip(res, folds):
            oof[te] = pred
            fold_metrics.append(metrics(y[te], pred))
            unseen += n_un
        assert not np.isnan(oof).any(), "some rows were never predicted"
        repeats.append({
            "seed": seed,
            "pooled": metrics(y, oof),
            "fold_metrics": fold_metrics,
            "held_out_grades": [list(map(str, h)) if h is not None else None for _, _, h in folds],
            "unseen_category_values_at_transform": unseen,
            "oof": oof,
        })
    return repeats


def summarize(repeats):
    """Mean/std across repeats of pooled metrics; mean/std of fold-level R2."""
    s = {}
    for t in TARGET_COLS:
        s[t] = {}
        for k in ["R2", "MAE", "RMSE"]:
            v = np.array([r["pooled"][t][k] for r in repeats])
            s[t][k] = {"mean": float(v.mean()), "std": float(v.std(ddof=0))}
        fr2 = np.array([fm[t]["R2"] for r in repeats for fm in r["fold_metrics"]])
        s[t]["fold_R2"] = {"mean": float(fr2.mean()), "std": float(fr2.std(ddof=0)),
                           "min": float(fr2.min()), "max": float(fr2.max()), "n_folds": int(fr2.size)}
    return s


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 seed, for smoke testing only (writes to quick/)")
    ap.add_argument("--n-jobs", type=int, default=2)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")  # MLP ConvergenceWarning noise; counted separately below if needed

    out = OUT / "quick" if args.quick else OUT
    out.mkdir(parents=True, exist_ok=True)
    seeds = SEEDS[:1] if args.quick else SEEDS

    data_path = "data/materials_dataset.csv"
    data_hash_before = sha256(data_path)
    df = load_raw(data_path)
    n_grades = df[GROUP_COL].nunique()
    env = {"python": platform.python_version(), "sklearn": sklearn.__version__,
           "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__,
           "dataset_sha256": data_hash_before, "n_rows": len(df), "n_grades": int(n_grades),
           "seeds": seeds, "n_folds_grouped": N_FOLDS}
    print("ENV", json.dumps(env), flush=True)

    arms = {
        "grouped_6fold": (lambda s: grouped_splits(df, N_FOLDS, s), seeds),
        "grouped_LOGO": (lambda s: grouped_splits(df, n_grades, s), seeds[:1]),  # deterministic fold set
        "random_6fold": (lambda s: row_splits(df, N_FOLDS, s), seeds),
    }
    results, t0 = {}, time.time()
    for arm, (splitter, arm_seeds) in arms.items():
        results[arm] = {}
        for mname in MODEL_NAMES + ["mean_baseline"]:
            reps = run_arm(df, splitter, arm_seeds, mname, args.n_jobs)
            summ = summarize(reps)
            results[arm][mname] = {"summary": summ, "repeats": reps}
            line = " ".join(f"{t.split('_')[0]}:R2={summ[t]['R2']['mean']:.3f}" for t in TARGET_COLS)
            print(f"[{time.time()-t0:7.1f}s] {arm:14s} {mname:16s} {line}", flush=True)

    assert sha256(data_path) == data_hash_before, "dataset changed during run!"

    # ---- persist (JSON without raw OOF arrays; OOF saved to CSV for the LOGO + seed-42 grouped run)
    slim = {arm: {m: {"summary": v["summary"],
                      "per_repeat_pooled": [r["pooled"] for r in v["repeats"]],
                      "seeds": [r["seed"] for r in v["repeats"]],
                      "held_out_grades_per_fold": [r["held_out_grades"] for r in v["repeats"]],
                      "unseen_category_values_at_transform": [r["unseen_category_values_at_transform"] for r in v["repeats"]]}
                  for m, v in mv.items()} for arm, mv in results.items()}
    (out / "grouped_validation_metrics.json").write_text(json.dumps({"env": env, "results": slim}, indent=2))

    rows = []
    for arm, mv in slim.items():
        for m, v in mv.items():
            for t in TARGET_COLS:
                s = v["summary"][t]
                rows.append({"arm": arm, "model": m, "target": t,
                             "R2_mean": s["R2"]["mean"], "R2_std_over_repeats": s["R2"]["std"],
                             "MAE_mean": s["MAE"]["mean"], "MAE_std": s["MAE"]["std"],
                             "RMSE_mean": s["RMSE"]["mean"], "RMSE_std": s["RMSE"]["std"],
                             "foldR2_mean": s["fold_R2"]["mean"], "foldR2_std": s["fold_R2"]["std"],
                             "foldR2_min": s["fold_R2"]["min"], "n_folds": s["fold_R2"]["n_folds"]})
    pd.DataFrame(rows).to_csv(out / "grouped_validation_metrics.csv", index=False)

    # per-grade LOGO errors (held-out grade predicted by a model that never saw it)
    y = df[TARGET_COLS].values
    pg = []
    for m in MODEL_NAMES + ["mean_baseline"]:
        oof = results["grouped_LOGO"][m]["repeats"][0]["oof"]
        for g, idx in df.groupby(GROUP_COL).indices.items():
            for i, t in enumerate(TARGET_COLS):
                pg.append({"model": m, "grade": g, "n": len(idx), "target": t,
                           "MAE": float(mean_absolute_error(y[idx, i], oof[idx, i])),
                           "bias_mean_error": float((oof[idx, i] - y[idx, i]).mean()),
                           "true_mean": float(y[idx, i].mean())})
    pd.DataFrame(pg).to_csv(out / "per_grade_LOGO_errors.csv", index=False)

    if not args.quick:
        # fold assignment manifest for reproducibility
        man = {"grouped_6fold": {str(r["seed"]): r["held_out_grades"]
                                 for r in results["grouped_6fold"]["RandomForest"]["repeats"]}}
        (out / "fold_assignments.json").write_text(json.dumps(man, indent=2))
    print(f"DONE in {time.time()-t0:.1f}s; wrote {out}", flush=True)


if __name__ == "__main__":
    main()
