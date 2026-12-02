"""
=============================================================================
 RECONSTRUCTED / NEWLY WRITTEN MODULE
 Rewritten from scratch per the documented spec ("Closed-loop
 components"). Not recovered from the original project files.
=============================================================================

Closed-loop weight-adjustment PROPOSAL (heuristic, transparent, advisory).

This does NOT retrain any ML model and does NOT silently change the active
AHP weights. It reads outputs/feedback_log.csv (written by
feedback_system.py) and proposes a bounded nudge to the criterion weights:
if a criterion's value tends to be notably worse (relative to the
candidate pool) on materials that were "reject"-rated than on
"accept"-rated ones, that criterion's weight is nudged up slightly (the
recommender under-weighted it); the opposite nudge is proposed for
criteria that are worse on accepted picks. The proposal is capped at
+/-`max_adjustment` per criterion and always re-normalized to sum to 1.

The caller (the UI) decides whether to apply the proposed weights; nothing
here is applied automatically.
"""
import numpy as np
import pandas as pd

try:
    from feedback_system import load_feedback
except ImportError:  # pragma: no cover - fallback when imported as `src.closed_loop`
    from src.feedback_system import load_feedback


def propose_weight_adjustment(current_weights: dict, decision_matrix: pd.DataFrame,
                               benefit_flags: dict, max_adjustment: float = 0.05,
                               feedback_path: str = None):
    """
    current_weights: {criterion: weight} currently in use.
    decision_matrix: the criteria values for the candidate pool the feedback
                      relates to (rows indexed by material name).
    Returns (proposed_weights, explanation_str). If there isn't enough
    feedback (need >=1 accept AND >=1 reject) to compute a signal, returns
    (current_weights unchanged, explanation noting insufficient data).
    """
    feedback = load_feedback(feedback_path) if feedback_path else load_feedback()
    if feedback.empty:
        return dict(current_weights), "No feedback recorded yet; weights unchanged."

    accepted = feedback[feedback["rating"] == "accept"]["material_name"].tolist()
    rejected = feedback[feedback["rating"] == "reject"]["material_name"].tolist()
    accepted = [m for m in accepted if m in decision_matrix.index]
    rejected = [m for m in rejected if m in decision_matrix.index]

    if not accepted or not rejected:
        return dict(current_weights), (
            "Feedback log has only accept or only reject ratings so far "
            "(need both to compute a directional signal); weights unchanged."
        )

    cols = list(decision_matrix.columns)
    adjustments = {}
    for col in cols:
        col_vals = decision_matrix[col]
        rng = col_vals.max() - col_vals.min()
        if rng == 0:
            adjustments[col] = 0.0
            continue
        norm = (col_vals - col_vals.min()) / rng
        if not benefit_flags[col]:
            norm = 1 - norm  # so "higher normalized" always means "more favorable"

        acc_mean = norm.loc[accepted].mean()
        rej_mean = norm.loc[rejected].mean()
        # If rejected materials were notably worse on this criterion than
        # accepted ones, users seem to care about it more than currently
        # weighted -> nudge weight up (and vice versa).
        signal = float(np.clip(acc_mean - rej_mean, -1.0, 1.0))
        adjustments[col] = signal * max_adjustment

    proposed = {c: max(0.0, current_weights.get(c, 0.0) + adjustments[c]) for c in cols}
    total = sum(proposed.values())
    proposed = {c: v / total for c, v in proposed.items()}

    top_signal = max(adjustments, key=lambda c: abs(adjustments[c]))
    explanation = (
        f"Based on {len(accepted)} accepted / {len(rejected)} rejected recommendations, "
        f"the largest proposed nudge is on '{top_signal}' "
        f"({adjustments[top_signal]:+.3f}). Review before applying."
    )
    return proposed, explanation
