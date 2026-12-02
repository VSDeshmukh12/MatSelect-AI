"""
=============================================================================
 RECONSTRUCTED / NEWLY WRITTEN MODULE
 Rewritten from scratch per the documented spec ("Uncertainty
 quantification"). Not recovered from the original project files.
=============================================================================

Prediction-interval estimation for the Random Forest property-prediction
model.

Approach:
  - Random Forest gives, for a single input, one prediction per tree.
    Taking a percentile across the trees' predictions gives an empirical,
    model-internal spread (the "quantile via forest" trick, distinct from
    a quantile-regression forest, usable with a plain RandomForestRegressor).
  - PHASE 2 CORRECTION: earlier versions of this docstring said the band was
    width-calibrated from held-out RMSE. That was inaccurate: the multiplier
    in `_calibration_multiplier()` has always been fixed at 1.0, so NO
    calibration is applied. The band is the RAW 5th-95th percentile spread
    across trees. It is NOT calibrated, NOT conformal, and carries NO
    coverage guarantee. `"calibrated"` in the result is therefore always False.
  - Empirical coverage of this band, measured out-of-fold on the synthetic
    dataset (src/uncertainty_coverage.py ->
    outputs/grouped_validation/uncertainty_coverage.json), is far below the
    nominal 90% under grade-wise validation, i.e. the band is
    OVERCONFIDENT for unseen grades. Treat it as a relative tree-disagreement
    indicator, not as a probability statement. It reflects model variance
    only, not bias or real-world measurement scatter, and the data is synthetic.

This module only supports RandomForest (via MultiOutputRegressor) because
GradientBoosting/MLP estimators used here do not expose per-tree/per-
estimator predictions in the same way.
"""
import json
import os
import numpy as np

METRICS_PATH = "outputs/model_metrics.json"  # unused for calibration; kept for compatibility

INTERVAL_NOTE = ("Raw 5th-95th percentile spread across Random Forest trees. Uncalibrated, not conformal, "
                 "no coverage guarantee; measured grade-wise coverage is well below the nominal 90% "
                 "(see outputs/grouped_validation/uncertainty_coverage.json). Synthetic data.")


def _tree_predictions(rf_multioutput_model, X_scaled, target_idx):
    """
    rf_multioutput_model: sklearn MultiOutputRegressor wrapping one
        RandomForestRegressor per target (as produced by train_models.py).
    Returns array shape (n_trees, n_samples) of that target's per-tree preds.
    """
    estimator = rf_multioutput_model.estimators_[target_idx]
    if not hasattr(estimator, "estimators_"):
        raise TypeError("Uncertainty quantification requires a RandomForestRegressor "
                         "estimator (per-tree access).")
    tree_preds = np.stack([tree.predict(X_scaled) for tree in estimator.estimators_], axis=0)
    return tree_preds


def _calibration_multiplier(target_name, metrics_path=METRICS_PATH):
    """
    Returns (multiplier, calibration_applied).

    PHASE 2: the multiplier is ALWAYS 1.0 and calibration_applied is ALWAYS False -
    no RMSE-based (or any other) width adjustment is applied. The previous version returned
    True as the second value whenever metrics existed, which mislabelled raw tree-spread
    intervals as calibrated. `metrics_path` is kept only for signature compatibility.
    """
    return 1.0, False


def predict_with_uncertainty(rf_multioutput_model, X_scaled, target_cols,
                              targets_of_interest=("Tensile_Strength_MPa", "Yield_Strength_MPa"),
                              lower_pct=5, upper_pct=95):
    """
    Returns dict: {target_name: {"mean":.., "lower":.., "upper":.., "calibrated": False,
                                   "interval_note": str}}
    The interval is a RAW tree-percentile band: uncalibrated, no coverage guarantee.
    arrays are shape (n_samples,), one entry per row of X_scaled.
    Only targets in `targets_of_interest` (and present in target_cols) are computed.
    """
    results = {}
    for target in targets_of_interest:
        if target not in target_cols:
            continue
        idx = target_cols.index(target)
        tree_preds = _tree_predictions(rf_multioutput_model, X_scaled, idx)
        mean = tree_preds.mean(axis=0)
        lower = np.percentile(tree_preds, lower_pct, axis=0)
        upper = np.percentile(tree_preds, upper_pct, axis=0)
        multiplier, calibrated = _calibration_multiplier(target)
        half_width = (upper - lower) / 2 * multiplier
        center = (upper + lower) / 2
        results[target] = {
            "mean": mean,
            "lower": center - half_width,
            "upper": center + half_width,
            "calibrated": calibrated,  # always False (see _calibration_multiplier)
            "interval_note": INTERVAL_NOTE,
        }
    return results


if __name__ == "__main__":
    print(__doc__)
