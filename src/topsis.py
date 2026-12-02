"""
=============================================================================
 RECONSTRUCTED / NEWLY WRITTEN MODULE
 Rewritten from scratch per the documented spec (AHP-TOPSIS material
 recommendation). Not recovered from the original project files.
=============================================================================

TOPSIS (Technique for Order Preference by Similarity to Ideal Solution).

Standard formulation:
  1. Vector-normalize the decision matrix.
  2. Apply criterion weights.
  3. Determine ideal-best / ideal-worst per criterion (benefit vs cost).
  4. Compute Euclidean distance of each alternative to both ideals.
  5. Closeness coefficient C_i = D_worst / (D_best + D_worst); rank desc.
"""
import numpy as np
import pandas as pd


def topsis(decision_matrix: pd.DataFrame, weights: dict, benefit_flags: dict):
    """
    decision_matrix: rows = alternatives, columns = criteria (numeric).
    weights: {criterion: weight}; will be re-normalized to sum to 1.
    benefit_flags: {criterion: True/False} True = higher is better (benefit),
                   False = lower is better (cost).

    Returns a DataFrame copy of decision_matrix with two extra columns:
        Closeness_Coefficient (0-1, higher = better), TOPSIS_Rank (1 = best)
    """
    cols = list(decision_matrix.columns)
    missing = [c for c in cols if c not in weights or c not in benefit_flags]
    if missing:
        raise ValueError(f"Missing weights/benefit_flags for criteria: {missing}")

    # PHASE 1: input validation only (raises ValueError with a clear message; results for valid input are unchanged).
    if len(cols) == 0 or len(decision_matrix) == 0:
        raise ValueError("Decision matrix is empty (need at least one alternative and one criterion).")
    X = decision_matrix[cols].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Decision matrix contains NaN or infinite values.")
    _w = np.array([weights[c] for c in cols], dtype=float)
    if not np.isfinite(_w).all() or (_w < 0).any():
        raise ValueError("Weights must be finite and non-negative.")
    with np.errstate(over="ignore"):
        _w_sum = _w.sum()
    if not np.isfinite(_w_sum):   # individually finite weights can still overflow when summed
        raise ValueError("Weights must have a finite sum.")
    if _w_sum <= 0:
        raise ValueError("Weights must sum to a positive value.")

    # 1. Vector normalization
    denom = np.sqrt((X ** 2).sum(axis=0))
    denom[denom == 0] = 1.0
    norm = X / denom

    # 2. Apply weights (re-normalized to sum to 1 over the given columns)
    w_raw = np.array([weights[c] for c in cols], dtype=float)
    w = w_raw / w_raw.sum()
    weighted = norm * w

    # 3. Ideal best / worst
    ideal_best = np.zeros(len(cols))
    ideal_worst = np.zeros(len(cols))
    for j, c in enumerate(cols):
        if benefit_flags[c]:
            ideal_best[j] = weighted[:, j].max()
            ideal_worst[j] = weighted[:, j].min()
        else:
            ideal_best[j] = weighted[:, j].min()
            ideal_worst[j] = weighted[:, j].max()

    # 4. Distances
    d_best = np.sqrt(((weighted - ideal_best) ** 2).sum(axis=1))
    d_worst = np.sqrt(((weighted - ideal_worst) ** 2).sum(axis=1))

    # 5. Closeness coefficient
    denom_c = d_best + d_worst
    denom_c[denom_c == 0] = 1e-12
    closeness = d_worst / denom_c

    result = decision_matrix.copy()
    result["Closeness_Coefficient"] = np.round(closeness, 6)
    result["TOPSIS_Rank"] = result["Closeness_Coefficient"].rank(ascending=False, method="min").astype(int)
    return result.sort_values("TOPSIS_Rank")


if __name__ == "__main__":
    demo = pd.DataFrame({
        "Tensile_Strength_MPa": [900, 400, 650],
        "Cost_USD_per_kg": [8, 2, 4],
        "Density_g_cm3": [7.8, 2.7, 4.5],
    }, index=["A", "B", "C"])
    w = {"Tensile_Strength_MPa": 0.5, "Cost_USD_per_kg": 0.25, "Density_g_cm3": 0.25}
    b = {"Tensile_Strength_MPa": True, "Cost_USD_per_kg": False, "Density_g_cm3": False}
    print(topsis(demo, w, b))
