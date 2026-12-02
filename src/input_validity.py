"""
Input-validity checks for the Property Prediction tab (replaces the old category-wide min/max warning).

Why the old check was misleading (see CHANGELOG_V2.md, audit finding A1):
  * "Alloy" is a heterogeneous category (Brass 8.4-8.7 g/cm3, Ti-6Al-4V 4.4-4.5, Inconel 625 8.4-8.5,
    Stainless 304/316 ~8.0).  The default sliders (density 2.7, melting 650 C, cost 3 ...) were chosen for an
    aluminium-like material, so they fell outside the Alloy range and produced a warning for every default input.
  * Conversely, a category-wide min/max box is far too generous: density 6.0 + max service temperature 1000 C is
    INSIDE the Alloy box although no Alloy grade in the dataset is anywhere near that combination.
  * Corrosion_Resistance and Recyclability are constant within every grade, and the old check ignored them:
    e.g. Alloy + "Low" corrosion resistance has never been observed but produced no warning.

This module reports three separate, plainly worded facts and never hides or suppresses a warning:
  level 0  OUTSIDE_CATEGORY_RANGE   a numeric input is outside the observed range of the chosen category -> extrapolation
  level 1  UNOBSERVED_COMBINATION   every numeric input is inside the category range, but the combination is not
                                    covered by any single grade of that category (inside no grade's range box, or the
                                    corrosion/recyclability pair never occurs for the category), or the input is farther
                                    from every training row than 95 % of the training rows are from their own nearest neighbour
  level 2  WITHIN_OBSERVED_GRADE    inside the range box of at least one real grade (names listed)

Everything is computed from data/materials_dataset.csv only; nothing is estimated or invented.
Pure functions (no Streamlit) so they are unit-tested in tests/test_v2_input_validity.py.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NUMERIC_FEATURES = ["Density_g_cm3", "Melting_Point_C", "Max_Service_Temp_C", "Cost_USD_per_kg",
                    "Machinability_Index_1to10", "Sustainability_Score_0to100"]
LABELS = {"Density_g_cm3": "Density (g/cm3)", "Melting_Point_C": "Melting point (C)",
          "Max_Service_Temp_C": "Max service temperature (C)", "Cost_USD_per_kg": "Cost (USD/kg)",
          "Machinability_Index_1to10": "Machinability index (1-10)",
          "Sustainability_Score_0to100": "Sustainability score (0-100)"}
SLIDER_STEP = {"Density_g_cm3": 0.01, "Melting_Point_C": 1, "Max_Service_Temp_C": 1, "Cost_USD_per_kg": 0.1,
               "Machinability_Index_1to10": 0.1, "Sustainability_Score_0to100": 1}
NN_QUANTILE = 0.95

LEVEL_OUTSIDE, LEVEL_UNOBSERVED, LEVEL_OBSERVED = 0, 1, 2


@dataclass
class InputCheck:
    category: str
    level: int
    outside_category: list = field(default_factory=list)     # [(feature, value, lo, hi)]
    categorical_combo_seen: bool = True
    categorical_combos_in_category: list = field(default_factory=list)   # [(corrosion, recyclability)]
    matching_grades: list = field(default_factory=list)      # grades whose range box contains every numeric input
    nearest_grade: str = ""
    nearest_grade_gap: dict = field(default_factory=dict)    # {feature: distance outside that grade's range}
    nn_distance: float = float("nan")
    nn_threshold: float = float("nan")
    far_from_data: bool = False

    @property
    def ok(self):
        return self.level == LEVEL_OBSERVED

    def messages(self):
        """Plain-language warnings (empty list == nothing to warn about)."""
        msgs = []
        if self.outside_category:
            parts = [f"{LABELS[f]} = {v:g} (observed {lo:g} to {hi:g})" for f, v, lo, hi in self.outside_category]
            msgs.append(f"Outside the observed range of category '{self.category}': " + "; ".join(parts)
                        + ". The prediction is an extrapolation beyond the training data.")
        if not self.categorical_combo_seen:
            seen = ", ".join(f"{c}/{r}" for c, r in self.categorical_combos_in_category)
            msgs.append(f"The combination of corrosion resistance and recyclability you chose has never been observed "
                        f"for category '{self.category}' (observed: {seen}). In this dataset both attributes are fixed per grade.")
        if not self.outside_category and not self.matching_grades:
            gap = ", ".join(f"{LABELS[f]} off by {d:g}" for f, d in self.nearest_grade_gap.items()) or "n/a"
            msgs.append(f"Every value is inside the '{self.category}' category range, but the combination lies within "
                        f"no single grade's observed range (closest grade: {self.nearest_grade}; {gap}). "
                        f"The category contains very different grades, so the model is interpolating between grades "
                        f"in a region with no data.")
        if self.far_from_data:
            msgs.append(f"Distance to the nearest training row ({self.nn_distance:.2f}) is larger than for 95% of training "
                        f"rows (threshold {self.nn_threshold:.2f}, standardised features): treat as extrapolation.")
        return msgs


def category_ranges(df: pd.DataFrame, category: str) -> pd.DataFrame:
    sub = df[df["Material_Category"] == category]
    return pd.DataFrame({"min": sub[NUMERIC_FEATURES].min(), "median": sub[NUMERIC_FEATURES].median(),
                         "max": sub[NUMERIC_FEATURES].max()})


def grade_ranges(df: pd.DataFrame, category: str) -> dict:
    sub = df[df["Material_Category"] == category]
    return {g: (d[NUMERIC_FEATURES].min(), d[NUMERIC_FEATURES].max()) for g, d in sub.groupby("Material_Name")}


def grades_in_category(df: pd.DataFrame, category: str) -> list:
    """Grades of the category, most rows first (the first one is used as the default starting point)."""
    sub = df[df["Material_Category"] == category]
    return list(sub["Material_Name"].value_counts().index)


def grade_defaults(df: pd.DataFrame, grade: str) -> dict:
    """Median of each numeric feature of ONE real grade, rounded to the slider step and kept inside that grade's
    observed range, so the starting point of the sliders is always an observed region (never a blend of grades)."""
    sub = df[df["Material_Name"] == grade]
    out = {}
    for f in NUMERIC_FEATURES:
        step = SLIDER_STEP[f]
        lo_raw, hi_raw = float(sub[f].min()), float(sub[f].max())
        lo_in = round(np.ceil(round(lo_raw / step, 6)) * step, 6)
        hi_in = round(np.floor(round(hi_raw / step, 6)) * step, 6)
        v = round(round(float(sub[f].median()) / step) * step, 6)
        if lo_in <= hi_in:
            v = min(max(v, lo_in), hi_in)
        else:                      # range narrower than one slider step: use the raw median
            v = float(sub[f].median())
        out[f] = int(v) if step == 1 else v
    return out


def grade_categorical(df: pd.DataFrame, grade: str):
    """(corrosion, recyclability) of a grade; both are constant within every grade of this dataset."""
    sub = df[df["Material_Name"] == grade]
    return tuple(sub.groupby(["Corrosion_Resistance", "Recyclability"]).size().idxmax())


def _standardiser(df):
    return df[NUMERIC_FEATURES].std(ddof=0).replace(0, 1.0)


def nn_threshold(df: pd.DataFrame, category: str, q: float = NN_QUANTILE) -> float:
    """q-quantile of the leave-one-out nearest-neighbour distance among rows of the category (standardised)."""
    sd = _standardiser(df)
    X = (df.loc[df["Material_Category"] == category, NUMERIC_FEATURES] / sd).values
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    return float(np.quantile(D.min(axis=1), q))


def check_input(df: pd.DataFrame, category: str, values: dict, corrosion: str, recyclability: str) -> InputCheck:
    sub = df[df["Material_Category"] == category]
    rng = category_ranges(df, category)
    chk = InputCheck(category=category, level=LEVEL_OBSERVED)
    for f in NUMERIC_FEATURES:
        v, lo, hi = values[f], rng.loc[f, "min"], rng.loc[f, "max"]
        if v < lo or v > hi:
            chk.outside_category.append((f, float(v), float(lo), float(hi)))
    combos = sorted(set(map(tuple, sub[["Corrosion_Resistance", "Recyclability"]].drop_duplicates().values.tolist())))
    chk.categorical_combos_in_category = combos
    chk.categorical_combo_seen = (corrosion, recyclability) in combos

    gaps = {}
    for g, (lo, hi) in grade_ranges(df, category).items():
        gap = {f: float(max(lo[f] - values[f], values[f] - hi[f], 0.0)) for f in NUMERIC_FEATURES}
        gaps[g] = gap
        if all(d == 0.0 for d in gap.values()):
            chk.matching_grades.append(g)
    width = (rng["max"] - rng["min"]).replace(0, 1.0)
    nearest = min(gaps, key=lambda g: sum(gaps[g][f] / width[f] for f in NUMERIC_FEATURES))
    chk.nearest_grade = nearest
    chk.nearest_grade_gap = {f: d for f, d in gaps[nearest].items() if d > 0}

    sd = _standardiser(df)
    X = (sub[NUMERIC_FEATURES] / sd).values
    x = (pd.Series(values)[NUMERIC_FEATURES] / sd).values
    chk.nn_distance = float(np.sqrt(((X - x) ** 2).sum(axis=1)).min())
    chk.nn_threshold = nn_threshold(df, category)
    chk.far_from_data = chk.nn_distance > chk.nn_threshold

    if chk.outside_category:
        chk.level = LEVEL_OUTSIDE
    elif (not chk.categorical_combo_seen) or (not chk.matching_grades) or chk.far_from_data:
        chk.level = LEVEL_UNOBSERVED
    return chk
