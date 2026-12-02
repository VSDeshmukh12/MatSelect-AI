"""
=============================================================================
 RECONSTRUCTED / NEWLY WRITTEN MODULE
 Rewritten from scratch per the documented spec ("Recommendation
 explainability"). Not recovered from the original project files.
=============================================================================

Explains WHY a candidate material was ranked where it was by the
AHP-TOPSIS engine: decomposes each criterion's weighted, normalized
contribution and highlights what separates the top pick from the runner-up.
"""
import numpy as np
import pandas as pd


def explain_ranking(decision_matrix: pd.DataFrame, weights: dict, benefit_flags: dict,
                     material_labels=None, top_k=1):
    """
    decision_matrix: same input given to topsis.topsis() (rows=alternatives,
                      cols=criteria, index ideally = material identifiers).
    Returns a DataFrame: one row per criterion, columns =
        Weight, Normalized_Value (for the requested alternative),
        Weighted_Contribution, Direction ("benefit"/"cost").
    Also returns a short natural-language summary string.
    """
    cols = list(decision_matrix.columns)
    X = decision_matrix[cols].to_numpy(dtype=float)
    denom = np.sqrt((X ** 2).sum(axis=0))
    denom[denom == 0] = 1.0
    norm = X / denom
    w_raw = np.array([weights[c] for c in cols], dtype=float)
    w = w_raw / w_raw.sum()
    weighted = norm * w

    idx = 0  # explain the top-ranked alternative (row 0) by default
    row_label = decision_matrix.index[idx] if material_labels is None else material_labels[idx]

    breakdown = pd.DataFrame({
        "Criterion": cols,
        "Weight": w,
        "Normalized_Value": norm[idx],
        "Weighted_Contribution": weighted[idx],
        "Direction": ["benefit" if benefit_flags[c] else "cost (minimized)" for c in cols],
    }).sort_values("Weighted_Contribution", ascending=False).reset_index(drop=True)

    top_driver = breakdown.iloc[0]
    summary = (
        f"'{row_label}' ranks highly primarily due to '{top_driver['Criterion']}' "
        f"(weighted contribution {top_driver['Weighted_Contribution']:.3f} of total "
        f"{breakdown['Weighted_Contribution'].sum():.3f}), weighted at "
        f"{top_driver['Weight']:.2f} in the selected application profile."
    )
    return breakdown, summary


def compare_top_two(ranked_with_topsis: pd.DataFrame, decision_matrix: pd.DataFrame,
                     weights: dict, benefit_flags: dict):
    """
    ranked_with_topsis: output of topsis.topsis(), already sorted by rank.
    Returns a short explanation of the closeness-coefficient gap between the
    top-1 and top-2 alternatives and which criteria contributed most to it.
    """
    if len(ranked_with_topsis) < 2:
        return "Only one candidate met the constraints; no comparison possible."

    top1, top2 = ranked_with_topsis.index[0], ranked_with_topsis.index[1]
    gap = (ranked_with_topsis["Closeness_Coefficient"].iloc[0]
           - ranked_with_topsis["Closeness_Coefficient"].iloc[1])

    cols = list(decision_matrix.columns)
    X = decision_matrix.loc[[top1, top2], cols].to_numpy(dtype=float)
    denom = np.sqrt((decision_matrix[cols].to_numpy(dtype=float) ** 2).sum(axis=0))
    denom[denom == 0] = 1.0
    norm = X / denom
    w_raw = np.array([weights[c] for c in cols], dtype=float)
    w = w_raw / w_raw.sum()
    weighted_diff = (norm[0] - norm[1]) * w

    biggest_idx = int(np.argmax(np.abs(weighted_diff)))
    biggest_col = cols[biggest_idx]

    return (
        f"Top pick '{top1}' beats runner-up '{top2}' by a closeness-coefficient "
        f"margin of {gap:.4f}. The largest single-criterion contributor to that "
        f"margin is '{biggest_col}' (weighted difference {weighted_diff[biggest_idx]:+.4f})."
    )
