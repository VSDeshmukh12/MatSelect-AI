"""
=============================================================================
 RECONSTRUCTED / NEWLY WRITTEN MODULE
 Rewritten from scratch per the documented spec ("Risk-aware ranking").
 Not recovered from the original project files.
=============================================================================

Risk-aware ranking (ADVISORY ONLY):
  - Uses the SAME candidate pool and AHP weights as the primary AHP-TOPSIS
    ranking.
  - Replaces the predicted Tensile Strength and Yield Strength columns with
    their LOWER prediction bounds (from uncertainty.py). NOTE: these bounds are RAW,
    UNCALIBRATED tree-percentile bounds (no coverage guarantee), so this variant is a
    heuristic sensitivity view, not a statistically calibrated risk assessment.
  - Leaves every other criterion unchanged.
  - Re-runs TOPSIS on this risk-adjusted decision matrix.
  - Reports whether the risk-aware top-1 differs from the primary top-1.

Per spec, risk-aware results are advisory and are NOT fed back into the
primary recommendation confidence score.
"""
try:
    from topsis import topsis
except ImportError:  # pragma: no cover - fallback when imported as `src.risk_ranking`
    from src.topsis import topsis


def risk_aware_rank(decision_matrix, weights, benefit_flags,
                     lower_bounds: dict):
    """
    decision_matrix: primary decision matrix used for the AHP-TOPSIS ranking
                      (rows=alternatives, cols=criteria).
    lower_bounds: {"Tensile_Strength_MPa": array-like, "Yield_Strength_MPa": array-like}
                  aligned by position with decision_matrix.index, from
                  uncertainty.predict_with_uncertainty(...)["lower"].

    Returns (risk_ranked_df, comparison_dict).
    """
    risk_matrix = decision_matrix.copy()
    for col, values in lower_bounds.items():
        if col in risk_matrix.columns:
            risk_matrix[col] = values

    primary_ranked = topsis(decision_matrix, weights, benefit_flags)
    risk_ranked = topsis(risk_matrix, weights, benefit_flags)

    primary_top1 = primary_ranked.index[0]
    risk_top1 = risk_ranked.index[0]

    comparison = {
        "primary_top1": primary_top1,
        "risk_aware_top1": risk_top1,
        "top1_changed": bool(primary_top1 != risk_top1),
        "advisory_only": True,
    }
    return risk_ranked, comparison
