"""
Hybrid Machine Learning + Deep Learning model training for mechanical
property prediction.

Note on tooling: the project spec (Objectives #4) calls for XGBoost and an
ANN via TensorFlow/Keras. This offline environment cannot install those
packages, so the equivalent, dependency-free scikit-learn models are used
instead and serve the same architectural role:
  - RandomForestRegressor   -> ensemble ML model
  - GradientBoostingRegressor -> boosted-tree ML model (XGBoost analogue)
  - MLPRegressor            -> feed-forward neural network (ANN / "DL" analogue)
Swap these for xgboost.XGBRegressor / a Keras Sequential model with no
change to the rest of the pipeline if those libraries are available in
your own environment (see requirements.txt).
"""
import json
import os
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

try:
    from preprocess import get_train_test_split, TARGET_COLS
except ImportError:  # pragma: no cover - fallback when imported as `src.train_models`
    from src.preprocess import get_train_test_split, TARGET_COLS

_ROOT = Path(__file__).resolve().parents[1]
# UPGRADE: anchored to the project root (independent of the launch directory).
MODELS_DIR = str(_ROOT / "models")
OUTPUTS_DIR = str(_ROOT / "outputs")
FORCE_FLAG = "--force-retrain"


def evaluate(y_true, y_pred, target_names):
    results = {}
    for i, name in enumerate(target_names):
        yt, yp = y_true.iloc[:, i], y_pred[:, i]
        results[name] = {
            "R2": round(r2_score(yt, yp), 4),
            "MAE": round(mean_absolute_error(yt, yp), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(yt, yp))), 2),
        }
    return results


def train_all_models(force_retrain: bool = False):
    """Retrains ALL models and OVERWRITES models/*.joblib, scaler, encoders,
    outputs/model_metrics.json and outputs/best_model.txt (the historical baseline).
    UPGRADE: refuses to run unless force_retrain=True (CLI: --force-retrain)."""
    if not force_retrain:
        raise RuntimeError(
            "Refusing to retrain: this would OVERWRITE the saved models, scaler, encoders, "
            "outputs/model_metrics.json and outputs/best_model.txt (the historical baseline). "
            f"Re-run with {FORCE_FLAG} only if you really intend to replace them.")
    bundle = get_train_test_split()
    Xtr, Xte = bundle["X_train_scaled"], bundle["X_test_scaled"]
    Ytr, Yte = bundle["Y_train"], bundle["Y_test"]
    target_cols = bundle["target_cols"]

    models = {
        "RandomForest": MultiOutputRegressor(
            RandomForestRegressor(n_estimators=150, max_depth=14, random_state=42)
        ),
        "GradientBoosting": MultiOutputRegressor(
            GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                       max_depth=3, random_state=42)
        ),
        "ANN_MLP": MultiOutputRegressor(
            MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                          solver="adam", max_iter=2000, random_state=42)
        ),
    }

    all_metrics = {}
    fitted = {}
    for name, model in models.items():
        model.fit(Xtr, Ytr)
        preds = model.predict(Xte)
        metrics = evaluate(Yte, preds, target_cols)
        all_metrics[name] = metrics
        fitted[name] = model
        joblib.dump(model, f"{MODELS_DIR}/{name}.joblib", compress=3)
        print(f"\n{name} performance:")
        for t, m in metrics.items():
            print(f"  {t:28s} R2={m['R2']:.3f}  MAE={m['MAE']:.2f}  RMSE={m['RMSE']:.2f}")

    joblib.dump(bundle["scaler"], f"{MODELS_DIR}/scaler.joblib")
    joblib.dump(bundle["encoders"], f"{MODELS_DIR}/encoders.joblib")
    with open(f"{OUTPUTS_DIR}/model_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    # Pick best overall model by mean R2 across targets -> "hybrid" ensemble
    avg_r2 = {name: np.mean([m["R2"] for m in metrics.values()])
              for name, metrics in all_metrics.items()}
    best_model_name = max(avg_r2, key=avg_r2.get)
    print(f"\nBest model (avg R2 across all properties): {best_model_name} "
          f"({avg_r2[best_model_name]:.3f})")

    with open(f"{OUTPUTS_DIR}/best_model.txt", "w") as f:
        f.write(best_model_name)

    return all_metrics, best_model_name, fitted, bundle


if __name__ == "__main__":
    if FORCE_FLAG not in sys.argv[1:]:
        sys.exit("Refusing to retrain: this would OVERWRITE the saved models, scaler, encoders, "
                 "outputs/model_metrics.json and outputs/best_model.txt (the historical baseline).\n"
                 f"Nothing was changed. Re-run with {FORCE_FLAG} only if you really intend to replace them.")
    os.chdir(_ROOT)  # preprocess.py reads data/ relative to the project root
    train_all_models(force_retrain=True)
