"""
=============================================================================
 RECONSTRUCTED / NEWLY WRITTEN MODULE
 Rewritten from scratch per the documented spec ("Application profiles").
 Not recovered from the original project files.

 REVISED (finalized 6-profile system) to match the documented profile set:
 General Engineering, Automotive, Aerospace, Biomedical, Marine,
 Manufacturing. Three profiles are direct renames of the prior 5-profile
 set's matrices (unchanged AHP logic, new name only); two (Biomedical,
 Marine) are newly authored using the same Saaty pairwise-comparison
 methodology as the existing profiles - see the ASSUMPTIONS note in each
 profile's "description" below. The prior "Sustainable / Green Design"
 profile is superseded and no longer offered as a selectable profile.
=============================================================================

Predefined engineering application profiles: each profile is an AHP
pairwise-comparison matrix (Saaty 1-9 scale) over the seven criteria used
in the recommendation engine. Profiles let a user pick a use case
("Automotive", "Aerospace", ...) instead of constructing a pairwise
matrix by hand.

Criteria order used throughout (must stay consistent with ahp.py / topsis.py
callers):
    0 Tensile_Strength_MPa
    1 Yield_Strength_MPa
    2 Fatigue_Strength_MPa
    3 Sustainability_Score_0to100
    4 Machinability_Index_1to10
    5 Cost_USD_per_kg        (cost criterion, minimized)
    6 Density_g_cm3          (cost criterion, minimized)

KNOWN LIMITATION (documented, not silently worked around): the AHP-TOPSIS
ranking criteria above do not include Corrosion_Resistance. Corrosion
resistance IS one of the 9 model input features (src/preprocess.py) used
for property prediction, but it is not one of the 7 criteria this
recommendation engine ranks materials on. This matters most for the
Biomedical and Marine profiles below, where corrosion/biocompatibility
resistance would ordinarily be a dominant selection criterion. Rather
than inventing a corrosion-based ranking criterion or a biocompatibility
score that does not exist in the dataset, these two profiles are built
using only the 7 existing criteria, with the corrosion-resistance gap
called out explicitly here and in their descriptions.
"""
try:
    from ahp import ahp_weights_from_pairwise
except ImportError:  # pragma: no cover - fallback when imported as `src.application_profiles`
    from src.ahp import ahp_weights_from_pairwise

CRITERIA = [
    "Tensile_Strength_MPa",
    "Yield_Strength_MPa",
    "Fatigue_Strength_MPa",
    "Sustainability_Score_0to100",
    "Machinability_Index_1to10",
    "Cost_USD_per_kg",
    "Density_g_cm3",
]

BENEFIT_FLAGS = {
    "Tensile_Strength_MPa": True,
    "Yield_Strength_MPa": True,
    "Fatigue_Strength_MPa": True,
    "Sustainability_Score_0to100": True,
    "Machinability_Index_1to10": True,
    "Cost_USD_per_kg": False,
    "Density_g_cm3": False,
}

# Each profile: 7x7 Saaty pairwise-comparison matrix, row/col order = CRITERIA.
# Exactly 6 profiles, matching the finalized documented profile set.
APPLICATION_PROFILES = {
    "General Engineering": {
        "description": "Balanced weighting across strength, cost, and durability "
                        "for general-purpose structural/engineering use. "
                        "(Renamed, unchanged AHP matrix, from the prior "
                        "'General Structural / Civil' profile.)",
        "matrix": [
            [1,    1,    1,    1,    1,    2,    1],
            [1,    1,    1,    1,    1,    2,    1],
            [1,    1,    1,    1,    1,    2,    1],
            [1,    1,    1,    1,    1,    1,    1],
            [1,    1,    1,    1,    1,    1,    1],
            [1 / 2, 1 / 2, 1 / 2, 1,  1,    1,    1],
            [1,    1,    1,    1,    1,    1,    1],
        ],
    },
    "Automotive": {
        "description": "Prioritizes low density and cost with adequate strength "
                        "for structural/body components. (Renamed, unchanged "
                        "AHP matrix, from the prior 'Automotive Lightweight' profile.)",
        "matrix": [
            [1,    2,    2,    1 / 2, 1,    2,    1 / 3],
            [1 / 2, 1,   1,    1 / 2, 1,    2,    1 / 3],
            [1 / 2, 1,   1,    1 / 2, 1,    2,    1 / 3],
            [2,    2,    2,    1,    2,    2,    1],
            [1,    1,    1,    1 / 2, 1,    1,    1 / 2],
            [1 / 2, 1 / 2, 1 / 2, 1 / 2, 1,   1,    1 / 3],
            [3,    3,    3,    1,    2,    3,    1],
        ],
    },
    "Aerospace": {
        "description": "Prioritizes tensile/fatigue strength and low density; "
                        "cost is a secondary concern. (Renamed, unchanged AHP "
                        "matrix, from the prior 'Aerospace Structural' profile.)",
        "matrix": [
            [1,    2,    2,    3,    3,    4,    2],
            [1 / 2, 1,   1,    2,    2,    3,    1],
            [1 / 2, 1,   1,    2,    2,    3,    1],
            [1 / 3, 1 / 2, 1 / 2, 1,  1,    2,    1 / 2],
            [1 / 3, 1 / 2, 1 / 2, 1,  1,    2,    1 / 2],
            [1 / 4, 1 / 3, 1 / 3, 1 / 2, 1 / 2, 1, 1 / 3],
            [1 / 2, 1,    1,    2,    2,    3,    1],
        ],
    },
    "Biomedical": {
        "description": "NEW profile (not a rename). Prioritizes fatigue strength "
                        "(cyclic in-service loading, e.g. implants) and "
                        "machinability (precision manufacturing), with tensile/"
                        "yield strength and density weighted moderately and cost "
                        "weighted lowest. ASSUMPTION / LIMITATION: biomedical "
                        "material selection is normally dominated by corrosion "
                        "resistance and biocompatibility, neither of which is a "
                        "ranking criterion in this engine (see module-level note "
                        "above) - Corrosion_Resistance exists only as a property-"
                        "prediction feature, not an AHP-TOPSIS criterion here.",
        "matrix": [
            [1,    1,    1 / 2, 2,    1 / 2, 3,    1],
            [1,    1,    1 / 2, 2,    1 / 2, 3,    1],
            [2,    2,    1,     3,    1,     4,    2],
            [1 / 2, 1 / 2, 1 / 3, 1,  1 / 3, 2,    1 / 2],
            [2,    2,    1,     3,    1,     3,    2],
            [1 / 3, 1 / 3, 1 / 4, 1 / 2, 1 / 3, 1,  1 / 3],
            [1,    1,    1 / 2, 2,    1 / 2, 3,    1],
        ],
    },
    "Marine": {
        "description": "NEW profile (not a rename). Prioritizes fatigue strength "
                        "(cyclic wave/structural loading) with tensile/yield "
                        "strength, machinability, and density weighted equally "
                        "next, and cost/sustainability weighted lowest. "
                        "ASSUMPTION / LIMITATION: marine material selection is "
                        "normally dominated by corrosion resistance (seawater "
                        "exposure), which is not a ranking criterion in this "
                        "engine (see module-level note above) - "
                        "Corrosion_Resistance exists only as a property-"
                        "prediction feature, not an AHP-TOPSIS criterion here.",
        "matrix": [
            [1,    1,    1 / 2, 2,    1,    2,    1],
            [1,    1,    1 / 2, 2,    1,    2,    1],
            [2,    2,    1,     3,    2,    3,    2],
            [1 / 2, 1 / 2, 1 / 3, 1,  1 / 2, 1,    1 / 2],
            [1,    1,    1 / 2, 2,    1,    2,    1],
            [1 / 2, 1 / 2, 1 / 3, 1,  1 / 2, 1,    1 / 2],
            [1,    1,    1 / 2, 2,    1,    2,    1],
        ],
    },
    "Manufacturing": {
        "description": "Prioritizes low cost and machinability (ease/economics "
                        "of production) over peak mechanical performance. "
                        "(Renamed, unchanged AHP matrix, from the prior "
                        "'Cost-Sensitive Consumer Product' profile.)",
        "matrix": [
            [1,    1,    1,    1,    1 / 2, 1 / 3, 1],
            [1,    1,    1,    1,    1 / 2, 1 / 3, 1],
            [1,    1,    1,    1,    1 / 2, 1 / 3, 1],
            [1,    1,    1,    1,    1 / 2, 1 / 3, 1],
            [2,    2,    2,    2,    1,    1 / 2, 2],
            [3,    3,    3,    3,    2,    1,     3],
            [1,    1,    1,    1,    1 / 2, 1 / 3, 1],
        ],
    },
}


def get_profile_weights(profile_name: str):
    """Returns (weights dict, ahp_result dict) for a named profile."""
    if profile_name not in APPLICATION_PROFILES:
        raise KeyError(f"Unknown application profile: {profile_name}")
    profile = APPLICATION_PROFILES[profile_name]
    ahp_result = ahp_weights_from_pairwise(profile["matrix"], CRITERIA)
    return ahp_result["weights"], ahp_result


def list_profiles():
    return {name: p["description"] for name, p in APPLICATION_PROFILES.items()}


if __name__ == "__main__":
    for name in APPLICATION_PROFILES:
        w, res = get_profile_weights(name)
        print(name, "CR=", round(res["consistency_ratio"], 3), "consistent=", res["consistent"])
        print("  ", {k: round(v, 3) for k, v in w.items()})
