"""
Phase 2 - single source of truth for the TWO validation-protocol metric sets.

  random_split_original : outputs/model_metrics.json  (HISTORICAL baseline, never modified)
      Single random row-wise 80/20 split. Every held-out row belongs to a grade that is
      also in training (Phase 1 audit: 200/200 rows; 99% grade-identifiability), so this
      protocol measures interpolation among already-seen grades.

  grouped_6fold         : outputs/grouped_validation/grouped_validation_metrics.json
      Grade-wise validation (group = Material_Name): 6 folds x 4 held-out grades,
      5 repeats, pooled out-of-fold metrics, preprocessing + models fit on training
      grades only. PRIMARY estimate for generalisation to UNSEEN grades.

  grouped_LOGO          : same file, leave-one-grade-out (24 folds).

Both are computed on SYNTHETIC data. Neither is external or real-world validation.
This module only READS metric files; it never writes to them.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_METRICS_PATH = ROOT / "outputs" / "model_metrics.json"
GROUPED_METRICS_PATH = ROOT / "outputs" / "grouped_validation" / "grouped_validation_metrics.json"
ORIGINAL_METRICS_SHA256_PATH = ROOT / "outputs" / "grouped_validation" / "ORIGINAL_METRICS_SHA256.txt"

TARGETS = ["Tensile_Strength_MPa", "Yield_Strength_MPa", "Hardness_HB",
           "Fatigue_Strength_MPa", "Thermal_Conductivity_W_mK"]
MODELS = ["RandomForest", "GradientBoosting", "ANN_MLP"]

PROTOCOL_ORIGINAL = "random_split_original"
PROTOCOL_GROUPED = "grouped_6fold"
PROTOCOL_LOGO = "grouped_LOGO"

PROTOCOL_LABELS = {
    PROTOCOL_ORIGINAL: "Original random row-wise split (historical, leakage-prone)",
    PROTOCOL_GROUPED: "Grade-wise validation, 6-fold (unseen grades; primary)",
    PROTOCOL_LOGO: "Grade-wise validation, leave-one-grade-out (unseen grades)",
}

PROTOCOL_EXPLANATION = (
    "**Original random split** - one random 80/20 row split. All 24 grades appear in both train and test "
    "(200/200 test rows share a grade with training), so scores reflect interpolation between rows of grades the "
    "model has already seen. Retained only as the historical baseline.\n\n"
    "**Grade-wise validation** - whole grades (grouped by `Material_Name`) are held out; encoders, scaler and models "
    "are fit on training grades only. This is the relevant estimate for predicting a grade the model has not seen. "
    "Primary figures are the mean over 5 random grade-to-fold assignments (6 folds x 4 held-out grades), "
    "computed on pooled out-of-fold predictions.\n\n"
    "**Both protocols use synthetic, reference-informed data.** Neither is external or real-world validation, "
    "and neither shows how accurate the models would be on measured material properties."
)

# Descriptive labels only (conventions, NOT statistical tests).
WEAK_R2_TIERS = "R2 <= 0: NO SKILL | 0 < R2 < 0.25: VERY WEAK | 0.25 <= R2 < 0.5: WEAK | R2 >= 0.5: MODEST"


def reliability_label(r2: float) -> str:
    """R2 <= 0 means no better than predicting the training mean. Tiers are descriptive conventions."""
    if r2 <= 0:
        return "NO SKILL"
    if r2 < 0.25:
        return "VERY WEAK"
    if r2 < 0.5:
        return "WEAK"
    return "MODEST"


def load_original(path: Path = ORIGINAL_METRICS_PATH) -> dict:
    """{model: {target: {R2, MAE, RMSE}}} exactly as stored (read-only)."""
    with open(path) as f:
        return json.load(f)


def _grouped_raw(path: Path = GROUPED_METRICS_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


def load_grouped(arm: str = PROTOCOL_GROUPED, path: Path = GROUPED_METRICS_PATH) -> dict:
    """{model: {target: {R2, MAE, RMSE, R2_std, MAE_std, RMSE_std}}} for a grouped arm.
    Means are over repeats of pooled out-of-fold metrics; *_std is the SD across repeats
    (0 for LOGO, which has a single deterministic fold set)."""
    res = _grouped_raw(path)["results"][arm]
    out = {}
    for model, v in res.items():
        if model == "mean_baseline":
            continue
        out[model] = {}
        for t, s in v["summary"].items():
            out[model][t] = {k: s[k]["mean"] for k in ("R2", "MAE", "RMSE")}
            out[model][t].update({f"{k}_std": s[k]["std"] for k in ("R2", "MAE", "RMSE")})
    return out


def load_baseline(arm: str = PROTOCOL_GROUPED, path: Path = GROUPED_METRICS_PATH) -> dict:
    """Training-mean predictor metrics under the given grouped arm: {target: {R2, MAE, RMSE}}."""
    s = _grouped_raw(path)["results"][arm]["mean_baseline"]["summary"]
    return {t: {k: s[t][k]["mean"] for k in ("R2", "MAE", "RMSE")} for t in s}


def load_protocol(protocol: str) -> dict:
    if protocol == PROTOCOL_ORIGINAL:
        return load_original()
    if protocol in (PROTOCOL_GROUPED, PROTOCOL_LOGO):
        return load_grouped(protocol)
    raise ValueError(f"Unknown protocol {protocol!r}; use one of {list(PROTOCOL_LABELS)}")


def comparison_table() -> pd.DataFrame:
    """Wide table: one row per (model, target) with all three metrics under each protocol."""
    orig, g, lo = load_original(), load_grouped(PROTOCOL_GROUPED), load_grouped(PROTOCOL_LOGO)
    base = load_baseline(PROTOCOL_GROUPED)
    rows = []
    for m in MODELS:
        for t in TARGETS:
            r = {"Model": m, "Property": t}
            for k in ("R2", "MAE", "RMSE"):
                r[f"{k} (original random split)"] = orig[m][t][k]
                r[f"{k} (grade-wise 6-fold)"] = g[m][t][k]
                r[f"{k} (grade-wise LOGO)"] = lo[m][t][k]
            r["R2 SD over repeats (grade-wise 6-fold)"] = g[m][t]["R2_std"]
            r["R2 change (grade-wise minus original)"] = g[m][t]["R2"] - orig[m][t]["R2"]
            r["R2 of training-mean baseline (grade-wise 6-fold)"] = base[t]["R2"]
            r["Reliability (grade-wise 6-fold R2)"] = reliability_label(g[m][t]["R2"])
            rows.append(r)
    return pd.DataFrame(rows)


def weak_results(arm: str = PROTOCOL_GROUPED, threshold: float = 0.25):
    """List of (model, target, R2, label) with R2 below `threshold` (negative values included)."""
    g = load_grouped(arm)
    return [(m, t, g[m][t]["R2"], reliability_label(g[m][t]["R2"]))
            for m in MODELS for t in TARGETS if g[m][t]["R2"] < threshold]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def original_metrics_unchanged() -> bool:
    """True if outputs/model_metrics.json still matches the SHA-256 recorded in Phase 2."""
    recorded = ORIGINAL_METRICS_SHA256_PATH.read_text().split()[0]
    return sha256_file(ORIGINAL_METRICS_PATH) == recorded
