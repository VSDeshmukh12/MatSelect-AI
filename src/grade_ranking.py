"""
Grade-level ranking (one row per material grade) - implements the approved GRADE_LEVEL_RANKING_SPEC.

NEW module. It does not modify, and does not replace, the existing specimen-level engine
(`recommend.recommend_materials_ahp_topsis`, `topsis.topsis`, `ahp.*`), which stays available unchanged as the
"individual records" view. The AHP weights are whatever the caller passes (normally
`application_profiles.get_profile_weights(profile)[0]`); the AHP calculation is untouched.

Calculation
-----------
1. Requirement flags. The five existing hard requirements (same inclusive inequalities as the specimen-level engine):
   min_tensile, min_yield, min_temp_capability (>=) and max_cost, max_density (<=). A record "meets requirements"
   when it satisfies all five.
2. Grade share f_g = records meeting all requirements / records of the grade, compared with the thresholds using exact
   integer/rational arithmetic (no floating-point drift at 90% / 50%).
3. Status: f >= 90% "meets"; 50% <= f < 90% "partial"; 0 < f < 50% "few"; f = 0 "none". "meets" and "partial" grades are
   ranked; "few" and "none" are listed in a separate table (never silently dropped).
4. Limiting requirement(s): the requirement(s) with the lowest individual passing share. If several requirements tie
   for the lowest share, ALL of them are reported, each with its own individual share (which can be higher than the
   combined share of records meeting every requirement). If the lowest share is 100% there is none.
5. Decision matrix: one row per ranked grade; value = arithmetic mean over ALL records of the grade.
6. Closeness: existing `topsis()` unchanged. Competition ranking (ties share the lowest rank, e.g. 1,2,2,4) on the
   6-d.p. closeness; display order of ties: higher share of records meeting requirements, then grade name A-Z.
7. One candidate, or candidates with no difference on any positively weighted criterion: closeness is NaN and is
   displayed as "n/a (...)", never as 0.
8. Dataset-resampling sensitivity (EXPERIMENTAL): the ranked pool and the weights are held fixed; each grade's records
   are resampled with replacement n_boot times (default 1000, seed 42), the grade means re-ranked, and the rank
   range (5th-95th percentile) and first-place share reported. Deterministic tie handling inside every resample: strict
   ordinal ranks from (resampled closeness descending, then the main-result display order). Grades are processed in
   sorted-name order and records within a grade in Material_ID order, so the result does not depend on the order of the
   input rows or of the pool list. It is NOT a confidence interval and has not been validated.

Shares of dataset records describe the dataset only; they are not probabilities or reliability statements.
"""
from fractions import Fraction
import numbers

import numpy as np
import pandas as pd

try:
    import grade_ranking_labels as L
    from application_profiles import CRITERIA, BENEFIT_FLAGS
    from topsis import topsis
except ImportError:  # pragma: no cover - fallback when imported as `src.grade_ranking`
    from src import grade_ranking_labels as L
    from src.application_profiles import CRITERIA, BENEFIT_FLAGS
    from src.topsis import topsis

# key -> (dataset column, operator, default meaning "no restriction")
REQUIREMENTS = {
    "min_tensile": ("Tensile_Strength_MPa", ">=", 0.0),
    "min_yield": ("Yield_Strength_MPa", ">=", 0.0),
    "min_temp_capability": ("Max_Service_Temp_C", ">=", 0.0),
    "max_cost": ("Cost_USD_per_kg", "<=", np.inf),
    "max_density": ("Density_g_cm3", "<=", np.inf),
}
DEFAULT_THETA_MEETS = 0.90
DEFAULT_THETA_PARTIAL = 0.50
DEFAULT_N_BOOT = 1000
DEFAULT_SEED = 42
RANKED_CODES = ("meets", "partial")


# ----------------------------------------------------------------------------- validation helpers
def _is_real(x):
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def normalise_constraints(constraints=None):
    """Complete the constraint dict with defaults and validate it. Raises ValueError for unknown keys, NaN, negative
    values, or a non-finite minimum."""
    cons = {k: v[2] for k, v in REQUIREMENTS.items()}
    for k, v in (constraints or {}).items():
        if k not in REQUIREMENTS:
            raise ValueError(f"Unknown requirement {k!r}; expected one of {list(REQUIREMENTS)}.")
        if not _is_real(v) or np.isnan(v):
            raise ValueError(f"Requirement {k!r} must be a number (got {v!r}).")
        if v < 0:
            raise ValueError(f"Requirement {k!r} must not be negative (got {v!r}).")
        if k.startswith("min_") and not np.isfinite(v):
            raise ValueError(f"Requirement {k!r} must be finite (got {v!r}).")
        cons[k] = float(v)
    return cons


def _frac(theta):
    return Fraction(str(float(theta)))   # '0.9' -> 9/10 exactly (Fraction(0.9) would not be)


def normalise_thresholds(thresholds=None):
    """thresholds: {'meets': 0.90, 'partial': 0.50}; requires 0 < partial <= meets <= 1."""
    t = {"meets": DEFAULT_THETA_MEETS, "partial": DEFAULT_THETA_PARTIAL}
    for k, v in (thresholds or {}).items():
        if k not in t:
            raise ValueError(f"Unknown threshold {k!r}; expected 'meets' or 'partial'.")
        t[k] = v
    for k, v in t.items():
        if not _is_real(v) or not np.isfinite(v):
            raise ValueError(f"Threshold {k!r} must be a finite number (got {v!r}).")
    if not (0 < t["partial"] <= t["meets"] <= 1):
        raise ValueError("Thresholds must satisfy 0 < partial <= meets <= 1.")
    return {"meets": float(t["meets"]), "partial": float(t["partial"])}


def _check_dataframe(df):
    need = ["Material_Name", "Material_Category"] + list(CRITERIA) + [v[0] for v in REQUIREMENTS.values()]
    missing = [c for c in dict.fromkeys(need) if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    if len(df) == 0:
        raise ValueError("Dataset is empty.")
    num = list(dict.fromkeys(list(CRITERIA) + [v[0] for v in REQUIREMENTS.values()]))
    vals = df[num].to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("Dataset contains NaN or infinite values in ranking columns.")
    if df["Material_Name"].isna().any():
        raise ValueError("Dataset contains records without a Material_Name.")
    if (df.groupby("Material_Name")["Material_Category"].nunique() > 1).any():
        raise ValueError("A material grade appears in more than one category.")


def _check_weights(weights):
    if not isinstance(weights, dict):
        raise ValueError("weights must be a dict {criterion: weight}.")
    missing = [c for c in CRITERIA if c not in weights]
    if missing:
        raise ValueError(f"Missing weights for criteria: {missing}")
    w = np.array([weights[c] for c in CRITERIA], dtype=float)
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Weights must be finite and non-negative.")
    with np.errstate(over="ignore"):
        s = w.sum()
    if not np.isfinite(s) or s <= 0:
        raise ValueError("Weights must have a positive, finite sum.")
    return {c: float(weights[c]) for c in CRITERIA}


def _no_spread(matrix, weights):
    """True if every positively weighted criterion is identical for all candidates (TOPSIS distances are then 0)."""
    return all(matrix[c].max() == matrix[c].min() for c in matrix.columns if weights[c] > 0)


# ----------------------------------------------------------------------------- 1. feasibility
def _requirement_pass_frame(df, cons):
    out = {}
    for key, (col, op, _) in REQUIREMENTS.items():
        out[key] = (df[col] >= cons[key]) if op == ">=" else (df[col] <= cons[key])
    return pd.DataFrame(out, index=df.index)


def grade_feasibility(df, constraints=None, theta_meets=DEFAULT_THETA_MEETS, theta_partial=DEFAULT_THETA_PARTIAL):
    """One row per grade (sorted by name): record counts, share of records meeting all requirements, status,
    per-requirement shares and ALL tied limiting requirements."""
    _check_dataframe(df)
    cons = normalise_constraints(constraints)
    th = normalise_thresholds({"meets": theta_meets, "partial": theta_partial})
    fm, fp = _frac(th["meets"]), _frac(th["partial"])

    passes = _requirement_pass_frame(df, cons)
    all_pass = passes.all(axis=1)
    grp = df["Material_Name"]
    n_rec = grp.groupby(grp).size()
    n_pass = all_pass.groupby(grp).sum().astype(int)
    req_counts = passes.groupby(grp).sum().astype(int)
    cat = df.groupby("Material_Name")["Material_Category"].first()

    rows = []
    for g in n_rec.index:                       # sorted by grade name
        n, p = int(n_rec[g]), int(n_pass[g])
        share = Fraction(p, n)
        code = "meets" if share >= fm else "partial" if share >= fp else "few" if p > 0 else "none"
        counts = {k: int(req_counts.loc[g, k]) for k in REQUIREMENTS}
        lowest = min(counts.values())
        limiting = () if lowest == n else tuple(k for k in REQUIREMENTS if counts[k] == lowest)
        row = {"Material_Name": g, "Material_Category": cat[g], "n_records": n, "n_pass": p,
               "pass_share": p / n, "status_code": code, "status_label": L.STATUS_LABELS[code],
               "records_text": L.records_text(p, n), "limiting_keys": limiting,
               "limiting_text": L.limiting_text(limiting, counts, n)}
        for k in REQUIREMENTS:
            row[f"share_{k}"] = counts[k] / n
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 2. matrix
def grade_decision_matrix(df, grades=None):
    """One row per grade; value = arithmetic mean of each criterion over ALL records of the grade."""
    _check_dataframe(df)
    means = df.groupby("Material_Name")[list(CRITERIA)].mean()
    if grades is not None:
        grades = list(grades)
        unknown = [g for g in grades if g not in means.index]
        if unknown:
            raise ValueError(f"Unknown grades: {unknown}")
        means = means.loc[grades]
    return means


# ----------------------------------------------------------------------------- 3. ranking
def _mean_meets(df, grades, cons):
    cols = list(dict.fromkeys(v[0] for v in REQUIREMENTS.values()))
    mm = df.groupby("Material_Name")[cols].mean().loc[grades]
    ok = pd.Series(True, index=mm.index)
    for key, (col, op, _) in REQUIREMENTS.items():
        ok &= (mm[col] >= cons[key]) if op == ">=" else (mm[col] <= cons[key])
    return ok


def rank_grades(df, weights, constraints=None, thresholds=None, top_n=None, benefit_flags=None):
    """Returns (ranked, not_ranked, meta). See module docstring. `ranked` is trimmed to top_n rows if given (positions
    are unchanged); meta['pool_order'] always holds the full ranked order."""
    _check_dataframe(df)
    w = _check_weights(weights)
    flags = BENEFIT_FLAGS if benefit_flags is None else benefit_flags
    cons = normalise_constraints(constraints)
    th = normalise_thresholds(thresholds)
    if top_n is not None and (not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1):
        raise ValueError("top_n must be a positive integer or None.")

    feas = grade_feasibility(df, cons, th["meets"], th["partial"])
    ranked_mask = feas["status_code"].isin(RANKED_CODES)
    pool = feas[ranked_mask].reset_index(drop=True)
    excluded = (feas[~ranked_mask].sort_values(["pass_share", "Material_Name"], ascending=[False, True])
                .reset_index(drop=True))
    meta = {"constraints": cons, "thresholds": th, "n_grades": len(feas), "n_ranked": len(pool),
            "n_not_ranked": len(excluded), "message": None, "closeness_na_reason": None,
            "tied_for_first": [], "pool_order": [], "closest": []}

    if pool.empty:
        shares = [Fraction(int(p), int(n)) for p, n in zip(feas["n_pass"], feas["n_records"])]   # exact tie test
        best = max(shares)
        if best == 0:
            meta["message"] = L.NO_RECORDS_MESSAGE
        else:
            top = feas[[s == best for s in shares]].sort_values("Material_Name")
            meta["closest"] = [{"name": r["Material_Name"], "n_pass": int(r["n_pass"]),
                                "n_records": int(r["n_records"]), "records_text": r["records_text"],
                                "limiting_keys": r["limiting_keys"], "limiting_text": r["limiting_text"]}
                               for _, r in top.iterrows()]
            meta["message"] = L.no_feasible_message(th["partial"], meta["closest"])
        return pool.assign(position=pd.Series(dtype=int), closeness=pd.Series(dtype=float)), excluded, meta

    names = list(pool["Material_Name"])
    X = grade_decision_matrix(df, names)

    na = "single" if len(names) == 1 else "identical" if _no_spread(X, w) else None
    if na is None:
        res = topsis(X, w, flags)
        closeness = res["Closeness_Coefficient"].reindex(names).to_numpy()
        position = res["TOPSIS_Rank"].reindex(names).to_numpy()
    else:
        closeness = np.full(len(names), np.nan)
        position = np.ones(len(names), dtype=int)
    meta["closeness_na_reason"] = na

    ranked = pool.copy()
    ranked.insert(0, "position", position.astype(int))
    ranked["closeness"] = closeness
    ranked["closeness_display"] = [L.closeness_display(c, na) for c in closeness]
    ranked["mean_meets_requirements"] = _mean_meets(df, names, cons).to_numpy()
    for c in CRITERIA:
        ranked[c] = X[c].to_numpy()
    ranked = ranked.sort_values(["position", "pass_share", "Material_Name"],
                                ascending=[True, False, True]).reset_index(drop=True)

    meta["pool_order"] = list(ranked["Material_Name"])
    first = ranked[ranked["position"] == 1]["Material_Name"].tolist()
    meta["tied_for_first"] = first if len(first) > 1 else []
    return (ranked if top_n is None else ranked.head(top_n)), excluded, meta


# ----------------------------------------------------------------------------- 4. resampling sensitivity (experimental)
def resampling_sensitivity(df, pool_order, weights, n_boot=DEFAULT_N_BOOT, seed=DEFAULT_SEED, benefit_flags=None):
    """EXPERIMENTAL dataset-resampling sensitivity. `pool_order` = the full ranked grade order from rank_grades
    (meta['pool_order']); it fixes the pool and supplies the tie-break order. Returns (sens_df, sens_meta).
    Not a confidence interval; not validated."""
    _check_dataframe(df)
    w = _check_weights(weights)
    flags = BENEFIT_FLAGS if benefit_flags is None else benefit_flags
    if not isinstance(n_boot, int) or isinstance(n_boot, bool) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer.")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    order = list(pool_order)
    if not order:
        raise ValueError("pool_order is empty; nothing to resample.")
    if len(set(order)) != len(order):
        raise ValueError("pool_order contains duplicate grades.")
    unknown = [g for g in order if g not in set(df["Material_Name"])]
    if unknown:
        raise ValueError(f"Unknown grades: {unknown}")

    names = sorted(order)                                  # RNG stream order is independent of the pool list order
    tie_rank = np.array([order.index(g) for g in names])   # main-result display order = tie-break
    groups = {}
    for g in names:
        sub = df[df["Material_Name"] == g]
        sub = (sub.sort_values("Material_ID", kind="mergesort") if "Material_ID" in sub.columns
               else sub.sort_values(list(CRITERIA), kind="mergesort"))   # canonical record order within a grade
        groups[g] = sub[list(CRITERIA)].to_numpy(dtype=float)

    m = len(names)
    applicable = m >= 2
    ranks = np.ones((n_boot, m), dtype=int)
    if applicable:
        rng = np.random.default_rng(seed)
        wd = {c: w[c] for c in CRITERIA}
        for b in range(n_boot):
            means = np.vstack([groups[g][rng.integers(0, len(groups[g]), len(groups[g]))].mean(axis=0)
                               for g in names])
            cc = topsis(pd.DataFrame(means, index=names, columns=list(CRITERIA)), wd, flags)[
                "Closeness_Coefficient"].reindex(names).to_numpy()
            idx = np.lexsort((tie_rank, -cc))              # closeness desc; ties -> main display order (strict ranks)
            r = np.empty(m, dtype=int)
            r[idx] = np.arange(1, m + 1)
            ranks[b] = r

    low = np.percentile(ranks, 5, axis=0, method="lower").astype(int)
    high = np.percentile(ranks, 95, axis=0, method="higher").astype(int)
    first = (ranks == 1).sum(axis=0).astype(int)
    sens = pd.DataFrame({"Material_Name": names, "n_records": [len(groups[g]) for g in names],
                         "rank_low": low, "rank_high": high, "first_place_count": first,
                         "first_place_share": first / n_boot}).set_index("Material_Name").loc[order]
    meta = {"title": L.RESAMPLING_TITLE, "caption": L.resampling_caption(n_boot, seed), "n_boot": n_boot,
            "seed": seed, "applicable": applicable, "pool_fixed": True, "weights_fixed": True,
            "tie_rule": L.RESAMPLING_TIE_RULE, "scope_note": L.RESAMPLING_SCOPE_NOTE,
            "rank_footnote": L.RESAMPLING_RANK_FOOTNOTE,
            "experimental": True, "confidence_interval": False}
    return sens, meta


def attach_sensitivity(ranked, sens, sens_meta):
    """Add resampling columns to a ranked table. The sensitivity note (70% / 90% display thresholds) is set on the
    first-listed top-ranked grade only; other rows get an empty note."""
    out = ranked.copy()
    cols = {"rank_low": [], "rank_high": [], "first_place_share": [], "rank_range_text": [],
            "first_place_text": [], "sensitivity_note": []}
    for i, g in enumerate(out["Material_Name"]):
        s = sens.loc[g]
        if not sens_meta["applicable"]:
            cols["rank_range_text"].append(L.SENS_NOT_APPLICABLE)
            cols["first_place_text"].append(L.SENS_NOT_APPLICABLE)
            cols["sensitivity_note"].append(L.SENS_NOT_APPLICABLE if i == 0 else "")
        else:
            lo, hi = int(s["rank_low"]), int(s["rank_high"])
            cols["rank_range_text"].append(str(lo) if lo == hi else f"{lo}-{hi}")
            cols["first_place_text"].append(f"{s['first_place_share'] * 100:.1f}%")
            cols["sensitivity_note"].append(
                L.sensitivity_note(s["first_place_count"], sens_meta["n_boot"]) if i == 0 else "")
        cols["rank_low"].append(int(s["rank_low"]))
        cols["rank_high"].append(int(s["rank_high"]))
        cols["first_place_share"].append(float(s["first_place_share"]))
    for k, v in cols.items():
        out[k] = v
    return out
