"""
=============================================================================
 RECONSTRUCTED / NEWLY WRITTEN MODULE
 This file was NOT recovered from the original project. It has been
 rewritten from scratch based on the documented project specification
 (AHP-TOPSIS material recommendation, application profiles) because the
 original source file was unavailable.
=============================================================================

Analytic Hierarchy Process (AHP) weight derivation.

Given a pairwise-comparison matrix over criteria (Saaty 1-9 scale), computes
normalized criteria weights and the consistency ratio (CR) used to validate
that the pairwise judgements are not contradictory (CR < 0.10 is
conventionally considered acceptable).
"""
import numpy as np

# Random Index (RI) table for consistency-ratio calculation (Saaty).
_RANDOM_INDEX = {
    1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12,
    6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49,
}

# PHASE 1 (input validation only; no change to any computed value for valid input).
# Saaty fundamental scale bounds used for the advisory scale warning.
_SAATY_MAX = 9.0


def _validate_pairwise(A, criteria):
    """Raise ValueError for a pairwise matrix that is not a valid positive reciprocal matrix.
    Returns a list of advisory warning strings (empty for the shipped profiles)."""
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] != len(criteria):
        raise ValueError("Pairwise matrix must be square and match len(criteria).")
    if len(set(criteria)) != len(criteria):
        raise ValueError("Criterion names must be unique.")
    if not np.isfinite(A).all():
        raise ValueError("Pairwise matrix contains NaN or infinite values.")
    if (A <= 0).any():
        raise ValueError("Pairwise matrix entries must be strictly positive.")
    if not np.allclose(np.diag(A), 1.0, rtol=0, atol=1e-9):
        raise ValueError("Pairwise matrix diagonal must be 1.")
    if not np.allclose(A * A.T, 1.0, rtol=1e-6, atol=0):
        raise ValueError("Pairwise matrix must be reciprocal (a[j][i] = 1 / a[i][j]).")
    notes = []
    if (A > _SAATY_MAX * (1 + 1e-9)).any() or (A < 1 / (_SAATY_MAX * (1 + 1e-9))).any():
        notes.append("Some judgements lie outside the Saaty 1-9 scale (1/9 to 9).")
    if A.shape[0] > max(_RANDOM_INDEX):
        notes.append(f"n={A.shape[0]} exceeds the Random Index table (n<=10); RI=1.49 is used as an "
                     "approximation, so the consistency ratio is indicative only.")
    return notes


def ahp_weights_from_pairwise(matrix, criteria):
    """
    matrix: (n x n) numpy array / nested list, Saaty pairwise comparisons.
            matrix[i][j] = how many times more important criterion i is
            than criterion j (matrix[j][i] = 1 / matrix[i][j]).
    criteria: list of n criterion names (row/col order of `matrix`).

    Returns dict with:
        weights            -> {criterion: weight}, sums to 1.0
        consistency_ratio  -> CR (float)
        consistent         -> bool, True if CR < 0.10
        lambda_max         -> principal eigenvalue estimate
    """
    A = np.array(matrix, dtype=float)
    scale_notes = _validate_pairwise(A, criteria)   # PHASE 1: raises ValueError for invalid matrices
    n = A.shape[0]

    # Normalize columns, then average rows -> principal eigenvector approximation
    col_sums = A.sum(axis=0)
    norm_matrix = A / col_sums
    weights_vec = norm_matrix.mean(axis=1)
    weights_vec = weights_vec / weights_vec.sum()

    # Consistency check
    weighted_sum_vec = A @ weights_vec
    lambda_max = float(np.mean(weighted_sum_vec / weights_vec))
    CI = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    RI = _RANDOM_INDEX.get(n, 1.49)
    CR = CI / RI if RI > 0 else 0.0

    return {
        "weights": {c: float(w) for c, w in zip(criteria, weights_vec)},
        "consistency_ratio": float(CR),
        "consistent": bool(CR < 0.10),
        "lambda_max": lambda_max,
        "warnings": scale_notes,   # PHASE 1: advisory notes (empty list for the shipped profiles)
    }


def weights_from_ranks(criteria, ranks):
    """
    Fallback / simplified weight derivation when a full pairwise matrix is
    not supplied: given a 1..N importance rank per criterion (1 = most
    important), derive weights via rank-sum normalization.

    ranks: dict {criterion: rank_int}
    """
    n = len(criteria)
    missing = [c for c in criteria if c not in ranks]
    if missing:
        raise ValueError(f"Missing ranks for criteria: {missing}")
    rank_values = np.array([ranks[c] for c in criteria], dtype=float)
    if not np.isfinite(rank_values).all() or (rank_values < 1).any() or (rank_values > n).any():
        raise ValueError(f"Ranks must be finite values between 1 and {n}.")
    if (rank_values != np.floor(rank_values)).any():   # PHASE 1: ranks are whole numbers (2.0 is accepted, 1.5 is not)
        raise ValueError("Ranks must be whole numbers.")
    inv = (n - rank_values + 1)
    w = inv / inv.sum()
    return {c: float(wi) for c, wi in zip(criteria, w)}


def normalize_weights(weights: dict):
    vals = np.array(list(weights.values()), dtype=float)
    if not np.isfinite(vals).all() or (vals < 0).any():   # PHASE 1: reject NaN/inf/negative weights
        raise ValueError("Weights must be finite and non-negative.")
    total = sum(weights.values())
    if not np.isfinite(total):   # PHASE 1: individually finite weights can still overflow when summed
        raise ValueError("Weights must have a finite sum.")
    if total <= 0:
        raise ValueError("Weights must sum to a positive value.")
    return {k: v / total for k, v in weights.items()}


if __name__ == "__main__":
    demo_criteria = ["Tensile_Strength_MPa", "Cost_USD_per_kg", "Density_g_cm3"]
    demo_matrix = [
        [1, 3, 2],
        [1 / 3, 1, 1 / 2],
        [1 / 2, 2, 1],
    ]
    result = ahp_weights_from_pairwise(demo_matrix, demo_criteria)
    print(result)
