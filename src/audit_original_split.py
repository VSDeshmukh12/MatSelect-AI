"""
Phase 1 audit (READ-ONLY) of the ORIGINAL random row-wise split.

Does not modify any original file or artifact. It:
  1. Re-creates the original split (src/preprocess.get_train_test_split) and
     measures how many held-out rows belong to a grade that is also in training.
  2. Checks which fit() calls in the original pipeline saw held-out rows
     (LabelEncoder is fit on the FULL dataframe before the split).
  3. Loads the saved scaler/models and checks them against the original split.
  4. Re-computes the saved models' test metrics and compares them with
     outputs/model_metrics.json (does the reported number reproduce?).

Run from the project root:  python src/audit_original_split.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess as orig  # noqa: E402  (original module, imported unchanged)

OUT = Path("outputs/grouped_validation")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    b = orig.get_train_test_split()
    raw = b["raw_df"]
    tr_idx, te_idx = b["X_train"].index, b["X_test"].index
    g_tr = set(raw.loc[tr_idx, "Material_Name"])
    g_te = set(raw.loc[te_idx, "Material_Name"])
    audit = {
        "n_rows": len(raw),
        "n_grades": raw["Material_Name"].nunique(),
        "n_train": len(tr_idx),
        "n_test": len(te_idx),
        "grades_in_train": len(g_tr),
        "grades_in_test": len(g_te),
        "grades_in_both_train_and_test": len(g_tr & g_te),
        "test_rows_whose_grade_is_in_train": int(raw.loc[te_idx, "Material_Name"].isin(g_tr).sum()),
        "test_rows_whose_grade_is_in_train_pct": round(
            100 * raw.loc[te_idx, "Material_Name"].isin(g_tr).mean(), 2),
    }

    # (2) Which preprocessing fits saw the test rows?
    audit["fit_scope"] = {
        "LabelEncoder (Material_Category, Corrosion_Resistance, Recyclability)":
            "fit on FULL dataset before split (encode_categoricals(df)) -> test rows seen",
        "StandardScaler": "fit on X_train only (correct)",
        "Models": "fit on X_train_scaled only (correct)",
    }

    # (3) Saved scaler vs. what the original split would produce
    saved_scaler = joblib.load("models/scaler.joblib")
    audit["saved_scaler_matches_train_split_fit"] = bool(
        np.allclose(saved_scaler.mean_, b["scaler"].mean_)
        and np.allclose(saved_scaler.scale_, b["scaler"].scale_))
    full_scaler_mean = b["encoded_df"][b["feature_cols"]].mean().values
    audit["saved_scaler_equals_full_data_mean"] = bool(np.allclose(saved_scaler.mean_, full_scaler_mean))

    # (4) Reproduce reported metrics from the SAVED models on the SAME split
    reported = json.load(open("outputs/model_metrics.json"))
    repro = {}
    max_diff = 0.0
    for name in ["RandomForest", "GradientBoosting", "ANN_MLP"]:
        m = joblib.load(f"models/{name}.joblib")
        pred = m.predict(b["X_test_scaled"])
        repro[name] = {}
        for i, t in enumerate(b["target_cols"]):
            yt = b["Y_test"].iloc[:, i]
            yp = pred[:, i]
            r = {"R2": round(r2_score(yt, yp), 4),
                 "MAE": round(mean_absolute_error(yt, yp), 2),
                 "RMSE": round(float(np.sqrt(mean_squared_error(yt, yp))), 2)}
            repro[name][t] = r
            for k in r:
                max_diff = max(max_diff, abs(r[k] - reported[name][t][k]))
    audit["saved_models_recompute_vs_reported_max_abs_diff"] = max_diff
    audit["saved_models_recomputed_metrics"] = repro

    json.dump(audit, open(OUT / "original_split_audit.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in audit.items() if k != "saved_models_recomputed_metrics"}, indent=2))


if __name__ == "__main__":
    main()
