"""
=============================================================================
 RECONSTRUCTED / NEWLY WRITTEN MODULE
 Rewritten from scratch per the documented spec ("topsis_sensitivity").
 Not recovered from the original project files.
=============================================================================

Weight sensitivity analysis for the AHP-TOPSIS ranking: perturbs each
criterion weight by +/- a range of percentages (renormalizing the rest)
and reports how often the top-1 recommendation changes. This gives a
simple, interpretable measure of how robust a recommendation is to
uncertainty/disagreement in the AHP weight elicitation.
"""
import numpy as np
import pandas as pd

try:
    from topsis import topsis
except ImportError:  # pragma: no cover - fallback when imported as `src.topsis_sensitivity`
    from src.topsis import topsis


def sensitivity_analysis(decision_matrix: pd.DataFrame, weights: dict, benefit_flags: dict,
                          perturbation_pcts=(-0.20, 0.20)):
    """
    Returns a DataFrame with one row per (criterion, perturbation) combo:
        Criterion, Perturbation_Pct, New_Top1, Top1_Changed
    plus a summary dict: {"stability_rate": float in [0,1]}
    """
    baseline_top1 = topsis(decision_matrix, weights, benefit_flags).index[0]
    rows = []
    for criterion in weights:
        for pct in perturbation_pcts:
            perturbed = dict(weights)
            perturbed[criterion] = max(1e-6, perturbed[criterion] * (1 + pct))
            total = sum(perturbed.values())
            perturbed = {c: v / total for c, v in perturbed.items()}

            new_top1 = topsis(decision_matrix, perturbed, benefit_flags).index[0]
            rows.append({
                "Criterion": criterion,
                "Perturbation_Pct": pct,
                "New_Top1": new_top1,
                "Top1_Changed": bool(new_top1 != baseline_top1),
            })

    result_df = pd.DataFrame(rows)
    stability_rate = 1.0 - result_df["Top1_Changed"].mean() if len(result_df) else 1.0
    return result_df, {"baseline_top1": baseline_top1, "stability_rate": float(stability_rate)}
