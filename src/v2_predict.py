"""
Loading and prediction for the improved v2 model bundles (models_v2/).  Pure functions, no Streamlit.

A bundle (written by build_models_v2.py) holds the fitted estimator, the train-only encoders/scaler, the chosen
hyper-parameters and the grade-grouped conformal half-width q (90 % nominal) per target.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V2_MODELS_DIR = ROOT / "models_v2"
TARGETS = ["Tensile_Strength_MPa", "Yield_Strength_MPa", "Hardness_HB", "Fatigue_Strength_MPa",
           "Thermal_Conductivity_W_mK"]


def load_bundles(models_dir: Path = V2_MODELS_DIR):
    """Returns (bundles, errors). A bundle that cannot be unpickled (scikit-learn version mismatch) is reported, not fatal."""
    models_dir = Path(models_dir)
    mp_ = models_dir / "v2_manifest.json"
    if not mp_.exists():
        return {}, {"models_v2": f"file not found: {mp_} (run `python src/build_models_v2.py`)"}
    manifest = json.loads(mp_.read_text())
    bundles, errors = {}, {}
    for fam, info in manifest["bundles"].items():
        try:
            bundles[fam] = joblib.load(models_dir / info["file"])
        except Exception as exc:  # noqa: BLE001
            errors[fam] = f"{type(exc).__name__}: {exc}"
    return bundles, errors


def predict(bundle: dict, rows: pd.DataFrame):
    """rows: DataFrame with the 9 raw feature columns (categorical columns as strings).
    Returns (pred, lower, upper) arrays (n, 5); the interval is pred +/- the stored conformal half-width."""
    X = rows[bundle["feature_cols"]].copy()
    for col, enc in bundle["encoders"].items():
        X[col] = enc.transform(X[[col]]).ravel()
    pred = np.asarray(bundle["estimator"].predict(bundle["scaler"].transform(X)))
    q = np.asarray(bundle["conformal_q_90_gradewise"])
    return pred, pred - q, pred + q
