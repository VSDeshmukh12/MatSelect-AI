"""
Single source of truth for every v2 number shown in the dashboard, figures and PDF.

Everything is read from outputs/v2_validation/validation_summary.json (written by run_validation_v2.py).
Nothing here computes a new score; it only reads, tabulates and labels.  Every consumer records the SHA-256 of
the summary file (summary_sha256()) so tests/test_v2_consistency.py can prove the dashboard, figures and PDF
were built from the same metric file.
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_protocols as mp  # noqa: E402  (original loaders, unchanged)
import model_selection as msel  # noqa: E402  (EMSI formula, unchanged)

ROOT = Path(__file__).resolve().parents[1]
V2_DIR = ROOT / "outputs" / "v2_validation"
SUMMARY_PATH = V2_DIR / "validation_summary.json"
TARGETS = mp.TARGETS
TARGET_SHORT = {"Tensile_Strength_MPa": "Tensile", "Yield_Strength_MPa": "Yield", "Hardness_HB": "Hardness",
                "Fatigue_Strength_MPa": "Fatigue", "Thermal_Conductivity_W_mK": "Thermal cond."}

PROTOCOL_ORDER = ["random_6fold", "grade_6fold", "grade_LOGO", "category_LOCO_nocat", "category_LOCO_unkcat"]
PROTOCOL_SHORT = {"random_6fold": "Random 6-fold (leaky)", "grade_6fold": "Grade-wise 6-fold",
                  "grade_LOGO": "Grade-wise LOGO", "category_LOCO_nocat": "Leave-category-out (no category feature)",
                  "category_LOCO_unkcat": "Leave-category-out (category=unknown)"}
SELECTION_FAMILIES = ["RandomForest_tuned", "GradientBoosting_tuned", "ExtraTrees_tuned", "ANN_MLP_scaledY_tuned"]
SELECTION_PROTOCOL = "grade_6fold"
DECISIVE_WIN_PROB = 0.95   # descriptive convention for "clearly better", NOT a significance test


def summary_sha256(path: Path = SUMMARY_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def available(path: Path = SUMMARY_PATH) -> bool:
    return Path(path).exists()


def load_summary(path: Path = SUMMARY_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


def reliability(r2: float, ci=None) -> str:
    """Original descriptive tiers (metrics_protocols.reliability_label) + a flag when the grade-bootstrap CI reaches 0."""
    lab = mp.reliability_label(r2)
    if ci is not None and ci[0] <= 0 < r2:
        lab += " (CI includes 0)"
    return lab


def metrics_table(summary=None) -> pd.DataFrame:
    """Long table: protocol x family x target with mean/SD of R2, MAE, RMSE and the grade-bootstrap CI of R2."""
    s = summary or load_summary()
    rows = []
    for proto in PROTOCOL_ORDER:
        if proto not in s["protocols"]:
            continue
        for fam, r in s["protocols"][proto]["results"].items():
            for t in TARGETS:
                m = r["summary"][t]
                ci = r["ci_R2_seed0"][t]
                rows.append({"protocol": proto, "family": fam, "target": t, "n_seeds": len(r["seeds"]),
                             "R2": m["R2"]["mean"], "R2_sd": m["R2"]["std"], "R2_ci_lo": ci[0], "R2_ci_hi": ci[1],
                             "MAE": m["MAE"]["mean"], "RMSE": m["RMSE"]["mean"],
                             "fold_R2_mean": r["fold_R2_mean"][t], "fold_R2_min": r["fold_R2_min"][t],
                             "reliability": reliability(m["R2"]["mean"], ci)})
    return pd.DataFrame(rows)


def conformal_table(summary=None) -> pd.DataFrame:
    s = summary or load_summary()
    rows = []
    for proto in PROTOCOL_ORDER:
        if proto not in s["protocols"]:
            continue
        for fam, r in s["protocols"][proto]["results"].items():
            c, b = r.get("conformal_90"), r.get("rf_tree_band_5_95")
            for i, t in enumerate(TARGETS):
                if c:
                    rows.append({"protocol": proto, "family": fam, "target": t, "interval": "grade-grouped conformal 90%",
                                 "coverage": c["coverage_mean"][i], "mean_width": c["mean_width"][i],
                                 "width_over_target_sd": c["width_over_target_sd"][i],
                                 "worst_grade_coverage": c["per_grade_coverage_min"][i],
                                 "share_grades_cov_ge_0.8": c["share_grades_cov_ge_0.8"][i]})
                if b:
                    rows.append({"protocol": proto, "family": fam, "target": t,
                                 "interval": "RF tree 5-95 band (original, uncalibrated)",
                                 "coverage": b["coverage_mean"][i], "mean_width": b["mean_width"][i]})
    return pd.DataFrame(rows)


def metrics_dict(protocol: str, families=None, summary=None) -> dict:
    """{family: {target: {R2, MAE, RMSE}}} in the shape model_selection.compute_emsi_scores expects."""
    s = summary or load_summary()
    res = s["protocols"][protocol]["results"]
    fams = families or list(res)
    return {f: {t: {k: res[f]["summary"][t][k]["mean"] for k in ("R2", "MAE", "RMSE")} for t in TARGETS}
            for f in fams if f in res}


def emsi_selection(protocol: str = SELECTION_PROTOCOL, summary=None) -> dict:
    """EMSI (unchanged formula 0.5/0.25/0.25) over the tuned model families using NESTED v2 metrics.
    Adds the paired grade-bootstrap win probability of the winner over the runner-up (grade_6fold only)."""
    s = summary or load_summary()
    met = metrics_dict(protocol, SELECTION_FAMILIES, s)
    scores = msel.compute_emsi_scores(met)
    pairs = s.get("paired_bootstrap_grade_6fold_seed42", {}).get("pairs", {})
    out = {"protocol": protocol, "families": list(met), "properties": {}}
    for t in TARGETS:
        ranked = sorted(scores[t], key=lambda f: -scores[t][f])
        win, run = ranked[0], ranked[1]
        r2 = met[win][t]["R2"]
        ci = s["protocols"][protocol]["results"][win]["ci_R2_seed0"][t]
        p = None
        for k, v in pairs.items():
            a, b = k.split(" vs ")
            if protocol == "grade_6fold" and {a, b} == {win, run}:
                p = v[t] if a == win else 1 - v[t]
        out["properties"][t] = {"selected_family": win, "runner_up": run, "emsi_scores": scores[t], "R2": r2,
                                "R2_ci": ci, "reliability": reliability(r2, ci),
                                "win_prob_vs_runner_up": p,
                                "decisive": (p is not None and p >= DECISIVE_WIN_PROB)}
    return out


def headline_comparison(summary=None) -> pd.DataFrame:
    """Per target: original-protocol R2 (historical), original models under grade-wise, tuned best, deltas."""
    s = summary or load_summary()
    orig = mp.load_original()
    g = s["protocols"]["grade_6fold"]["results"]
    rows = []
    for t in TARGETS:
        base = {m: g[m]["summary"][t]["R2"]["mean"] for m in ("RandomForest", "GradientBoosting", "ANN_MLP")}
        best_orig = max(base, key=base.get)
        tuned = {f: g[f]["summary"][t]["R2"]["mean"] for f in SELECTION_FAMILIES if f in g}
        best_t = max(tuned, key=tuned.get)
        rows.append({"target": t, "historical_random_split_R2_best": max(orig[m][t]["R2"] for m in orig),
                     "gradewise_R2_best_original_model": base[best_orig], "best_original_model": best_orig,
                     "gradewise_R2_best_tuned_model": tuned[best_t], "best_tuned_model": best_t,
                     "delta_tuned_minus_original": tuned[best_t] - base[best_orig],
                     "mean_baseline_R2": g["MeanBaseline"]["summary"][t]["R2"]["mean"]})
    return pd.DataFrame(rows)
