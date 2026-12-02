"""
Intelligent Material Recommendation Engine.

Implements a multi-objective ranking (weighted, normalized scoring similar
to TOPSIS) over the materials dataset given engineering constraints:
load (min tensile/yield strength), temperature, weight (density), cost,
and sustainability. Returns a ranked shortlist with a 0-100 match score.
"""
from pathlib import Path

import pandas as pd
import numpy as np

# UPGRADE: anchored to this file (not the launch directory); same file as before when run from the project root.
DATA_PATH = str(Path(__file__).resolve().parents[1] / "data" / "materials_dataset.csv")

# Which direction is "better" for each criterion
BENEFIT_COLS = [
    "Tensile_Strength_MPa", "Yield_Strength_MPa", "Fatigue_Strength_MPa",
    "Thermal_Conductivity_W_mK", "Sustainability_Score_0to100",
    "Machinability_Index_1to10",
]
COST_COLS = ["Density_g_cm3", "Cost_USD_per_kg"]  # lower is better


def load_materials():
    return pd.read_csv(DATA_PATH)


def recommend_materials(
    min_tensile=0, min_yield=0, min_temp_capability=0,
    max_cost=np.inf, max_density=np.inf,
    weights=None, top_n=10, df=None, unique_grades=True,
):
    """
    Filters materials meeting hard constraints, then ranks survivors with a
    weighted-normalized multi-criteria score (higher = better match).

    weights: dict overriding default importance of each benefit criterion,
             e.g. {"Cost_USD_per_kg": 0.4, "Sustainability_Score_0to100": 0.3}
    unique_grades: if True (default), the shortlist keeps only the best-scoring row
             per Material_Name, so one grade cannot fill several positions. Scoring and
             min-max normalization are computed on the full feasible pool exactly as
             before; only the final shortlist is de-duplicated. False restores the
             original behaviour (one row per specimen, duplicates possible).
    """
    if df is None:
        df = load_materials()

    default_weights = {
        "Tensile_Strength_MPa": 0.20,
        "Yield_Strength_MPa": 0.15,
        "Fatigue_Strength_MPa": 0.10,
        "Sustainability_Score_0to100": 0.15,
        "Machinability_Index_1to10": 0.10,
        "Cost_USD_per_kg": 0.20,   # cost criterion, minimized
        "Density_g_cm3": 0.10,     # weight criterion, minimized
    }
    if weights:
        default_weights.update(weights)
    w = default_weights

    # ---- Hard constraint filtering ----
    filtered = df[
        (df["Tensile_Strength_MPa"] >= min_tensile) &
        (df["Yield_Strength_MPa"] >= min_yield) &
        (df["Max_Service_Temp_C"] >= min_temp_capability) &
        (df["Cost_USD_per_kg"] <= max_cost) &
        (df["Density_g_cm3"] <= max_density)
    ].copy()

    if filtered.empty:
        return filtered, "No materials satisfy the given constraints."

    # ---- Normalize (min-max) each criterion 0-1 ----
    norm = pd.DataFrame(index=filtered.index)
    for col in ["Tensile_Strength_MPa", "Yield_Strength_MPa", "Fatigue_Strength_MPa",
                "Sustainability_Score_0to100", "Machinability_Index_1to10"]:
        rng = filtered[col].max() - filtered[col].min()
        norm[col] = (filtered[col] - filtered[col].min()) / rng if rng > 0 else 1.0

    for col in ["Cost_USD_per_kg", "Density_g_cm3"]:  # lower is better -> invert
        rng = filtered[col].max() - filtered[col].min()
        norm[col] = 1 - ((filtered[col] - filtered[col].min()) / rng) if rng > 0 else 1.0

    # ---- Weighted score ----
    score = sum(norm[col] * w.get(col, 0) for col in norm.columns)
    filtered["Match_Score"] = (score / sum(w.values()) * 100).round(1)

    ranked = filtered.sort_values("Match_Score", ascending=False)
    if unique_grades:
        ranked = ranked.drop_duplicates(subset="Material_Name", keep="first")
    ranked = ranked.head(top_n)
    cols_to_show = [
        "Material_ID", "Material_Name", "Material_Category", "Match_Score",
        "Tensile_Strength_MPa", "Yield_Strength_MPa", "Density_g_cm3",
        "Cost_USD_per_kg", "Sustainability_Score_0to100", "Recommended_Application"
    ]
    return ranked[cols_to_show].reset_index(drop=True), None


if __name__ == "__main__":
    # Example: lightweight, high-strength, cost-sensitive automotive bracket
    result, err = recommend_materials(
        min_tensile=300, min_yield=200, max_density=5.0, max_cost=15,
        top_n=10,
    )
    if err:
        print(err)
    else:
        print(result.to_string(index=False))


# =============================================================================
# RECONSTRUCTED / NEWLY WRITTEN ADDITION (everything below this line)
# The functions above this point are the original baseline recommendation
# engine and are UNCHANGED. The AHP-TOPSIS engine below is new code written
# per the documented project spec; it was not recovered from the original
# project and is additive - it does not alter recommend_materials() above,
# so existing (baseline) behavior/imports keep working unmodified.
# =============================================================================
try:
    from application_profiles import CRITERIA as _AHP_CRITERIA, BENEFIT_FLAGS as _AHP_BENEFIT_FLAGS
    from topsis import topsis as _topsis
except ImportError:  # pragma: no cover - fallback when imported as `src.recommend`
    from src.application_profiles import CRITERIA as _AHP_CRITERIA, BENEFIT_FLAGS as _AHP_BENEFIT_FLAGS
    from src.topsis import topsis as _topsis


def recommend_materials_ahp_topsis(
    weights: dict,
    min_tensile=0, min_yield=0, min_temp_capability=0,
    max_cost=np.inf, max_density=np.inf,
    top_n=10, df=None,
):
    """
    Advanced recommendation engine: same hard-constraint filtering as
    recommend_materials(), but ranks survivors with AHP-derived weights fed
    into a proper TOPSIS ranking (see topsis.py) instead of the baseline's
    simple weighted-normalized score. Operates on the dataset's measured
    property columns (same criteria set as application_profiles.CRITERIA).

    weights: {criterion: weight} - typically from
             application_profiles.get_profile_weights(profile_name) or
             ahp.ahp_weights_from_pairwise(custom_matrix, criteria).

    Returns (ranked_df_indexed_by_material_id, decision_matrix, error_or_None).
    decision_matrix is returned so callers can feed it into
    recommendation_explainer / risk_ranking / topsis_sensitivity without
    recomputing the filter.

    NOTE: TOPSIS is evaluated on the feasible specimen pool, which preserves
    the measured-row information used for normalization.  For the user-facing
    shortlist, same-grade duplicate rows are excluded by Material_Name so that
    one named material grade cannot occupy multiple recommendation positions.
    """
    if df is None:
        df = load_materials()

    if top_n < 0:   # PHASE 1: a negative top_n silently dropped rows from the end of the shortlist
        raise ValueError("top_n must be >= 0.")

    filtered = df[
        (df["Tensile_Strength_MPa"] >= min_tensile) &
        (df["Yield_Strength_MPa"] >= min_yield) &
        (df["Max_Service_Temp_C"] >= min_temp_capability) &
        (df["Cost_USD_per_kg"] <= max_cost) &
        (df["Density_g_cm3"] <= max_density)
    ].copy()

    if filtered.empty:
        return None, None, "No materials satisfy the given constraints."

    filtered = filtered.set_index("Material_ID")
    decision_matrix = filtered[_AHP_CRITERIA]

    ranked_all = _topsis(decision_matrix, weights, _AHP_BENEFIT_FLAGS)

    # The dataset contains multiple specimen rows for the same named material
    # grade.  Keep only the first-ranked specimen for each Material_Name so the
    # user-facing shortlist represents distinct material grades rather than
    # repeated rows of the same grade.  The TOPSIS normalization is still
    # performed on the full feasible specimen pool before this display-level
    # duplicate exclusion.
    unique_grade_mask = ~filtered.loc[ranked_all.index, "Material_Name"].duplicated()
    ranked = ranked_all.loc[unique_grade_mask].head(top_n)

    display = filtered.loc[ranked.index, ["Material_Name", "Material_Category"]].join(
        ranked[["Closeness_Coefficient", "TOPSIS_Rank"] + _AHP_CRITERIA]
    )
    return display, decision_matrix, None
