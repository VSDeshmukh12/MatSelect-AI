"""
=============================================================================
 RECONSTRUCTED / NEWLY WRITTEN MODULE
 Rewritten from scratch per the documented spec ("EMSI model selection").
 Not recovered from the original project files.
=============================================================================

EMSI - Engineering Model Selection Index.

Rather than picking a single "best overall" model (as the baseline
train_models.py does via mean R2), EMSI scores each trained model
*per predicted property* using a weighted combination of normalized R2,
MAE, and RMSE (each metric normalized 0-1 across the competing models for
that property, so scale differences between properties don't distort the
comparison). The property-wise winners are then used together as a
"hybrid" ensemble: each mechanical property is predicted by whichever
model scored best for that specific property.

This module only *selects*; it never fabricates metrics. If
the requested metrics file is missing or a model referenced in it has no
corresponding .joblib file, callers get a clear error rather than a
silent fallback.

--- PHASE 2 CHANGE: protocol-aware selection -------------------------------
Selection is now tied to an explicit validation PROTOCOL (see
src/metrics_protocols.py):

  protocol="grouped"  (DEFAULT)  grade-wise validation, 6-fold (mean of 5 repeats of pooled
                                 out-of-fold metrics). Use this for ANY selection intended to
                                 generalise to unseen grades / new materials.
  protocol="grouped_logo"        leave-one-grade-out variant (sensitivity check).
  protocol="random_split_historical"
                                 the original outputs/model_metrics.json (random row-wise split).
                                 HISTORICAL ONLY - it is leakage-prone and must not be used to
                                 justify performance on unseen grades.

The EMSI formula and metric weights (R2 0.5 / MAE 0.25 / RMSE 0.25, min-max normalised across the
competing models, per property) are UNCHANGED from the original; only the metric source changed.
Reproducibility: selection is a deterministic function of the metric JSON file (no randomness).
  python src/model_selection.py            # prints both protocols side by side
  python src/model_selection.py --write    # writes outputs/grouped_validation/emsi_selection_*.json

Caveats (also emitted per property by selection_report()):
  * Min-max normalisation over only 3 models exaggerates tiny differences (two models with
    R2 0.059 vs 0.057 get scores of 1.0 vs 0.0 on that metric). selection_report() therefore
    flags a property as a TIE when the winner's R2 lead is smaller than the SD of R2 across
    validation repeats.
  * EMSI picks the least-bad model, not a good one. selection_report() attaches a descriptive
    reliability label from the winner's grade-wise R2 (NO SKILL / VERY WEAK / WEAK / MODEST).
  * The scores come from SYNTHETIC data; they are not external or real-world validation.
  * The saved .joblib models are the ORIGINAL artifacts (fit on the random 80% split). The grade-wise
    metrics describe the same algorithms/hyper-parameters re-fit per fold on training grades only, and are
    the best available proxy for how the saved models behave on unseen grades.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

try:
    import metrics_protocols as mp
except ImportError:  # pragma: no cover - fallback when imported as `src.model_selection`
    from src import metrics_protocols as mp

METRICS_PATH = "outputs/model_metrics.json"  # ORIGINAL random-split metrics (historical baseline)

PROTOCOL_ALIASES = {
    "grouped": mp.PROTOCOL_GROUPED,
    "grouped_logo": mp.PROTOCOL_LOGO,
    "random_split_historical": mp.PROTOCOL_ORIGINAL,
}
DEFAULT_PROTOCOL = "grouped"

DEFAULT_METRIC_WEIGHTS = {"R2": 0.5, "MAE": 0.25, "RMSE": 0.25}


def load_metrics(path: str = None, protocol: str = DEFAULT_PROTOCOL):
    """Load {model: {property: {R2, MAE, RMSE}}} for the requested validation protocol.
    If `path` is given it overrides the protocol and is read as-is (legacy behaviour)."""
    if path is not None:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found. Run `python src/train_models.py` to generate it "
                "before using EMSI-based model selection.")
        with open(path) as f:
            return json.load(f)
    if protocol not in PROTOCOL_ALIASES:
        raise ValueError(f"Unknown protocol {protocol!r}; choose from {list(PROTOCOL_ALIASES)}")
    try:
        return mp.load_protocol(PROTOCOL_ALIASES[protocol])
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"{e.filename or e} not found. Grade-wise metrics are produced by "
            "`python src/validate_grouped.py`; original metrics by `python src/train_models.py`.") from e


def compute_emsi_scores(metrics: dict, metric_weights: dict = None):
    """
    metrics: {model_name: {property_name: {"R2":.., "MAE":.., "RMSE":..}}}
    Returns {property_name: {model_name: emsi_score}} (higher = better).
    """
    mw = metric_weights or DEFAULT_METRIC_WEIGHTS
    model_names = list(metrics.keys())
    if not model_names:
        raise ValueError("No models found in metrics.")
    properties = list(metrics[model_names[0]].keys())

    scores = {prop: {} for prop in properties}
    for prop in properties:
        r2 = np.array([metrics[m][prop]["R2"] for m in model_names])
        mae = np.array([metrics[m][prop]["MAE"] for m in model_names])
        rmse = np.array([metrics[m][prop]["RMSE"] for m in model_names])

        def norm_higher_better(x):
            rng = x.max() - x.min()
            return np.ones_like(x) if rng == 0 else (x - x.min()) / rng

        def norm_lower_better(x):
            rng = x.max() - x.min()
            return np.ones_like(x) if rng == 0 else (x.max() - x) / rng

        r2_n = norm_higher_better(r2)
        mae_n = norm_lower_better(mae)
        rmse_n = norm_lower_better(rmse)

        emsi = mw["R2"] * r2_n + mw["MAE"] * mae_n + mw["RMSE"] * rmse_n
        for m, s in zip(model_names, emsi):
            scores[prop][m] = float(round(s, 6))
    return scores


def select_best_model_per_property(metrics: dict = None, metric_weights: dict = None,
                                    protocol: str = DEFAULT_PROTOCOL):
    """Returns {property_name: best_model_name} using EMSI scores.
    `protocol` is only used when `metrics` is not supplied (default: grade-wise validation)."""
    metrics = metrics or load_metrics(protocol=protocol)
    scores = compute_emsi_scores(metrics, metric_weights)
    return {prop: max(model_scores, key=model_scores.get) for prop, model_scores in scores.items()}


def predict_with_emsi(models: dict, X_scaled, target_cols: list, best_per_property: dict = None):
    """
    models: {model_name: fitted_estimator} already loaded (e.g. via joblib).
    X_scaled: 2D array, already scaled the same way as training.
    target_cols: ordered list of target property names (must match training order).
    best_per_property: optional precomputed {property: model_name}; computed via
                        EMSI from the GRADE-WISE validation metrics if not supplied.

    Returns an (n_samples, n_targets) array where column j comes from the
    model selected as best for target_cols[j].
    """
    best_per_property = best_per_property or select_best_model_per_property()
    missing_models = {m for m in best_per_property.values() if m not in models}
    if missing_models:
        raise RuntimeError(
            f"EMSI selected model(s) {missing_models} not found among loaded models "
            f"{list(models.keys())}. Cannot fabricate predictions from a missing model."
        )

    n = X_scaled.shape[0]
    out = np.zeros((n, len(target_cols)))
    cache = {}
    for j, target in enumerate(target_cols):
        model_name = best_per_property[target]
        if model_name not in cache:
            cache[model_name] = models[model_name].predict(X_scaled)
        out[:, j] = cache[model_name][:, j]
    return out


def selection_report(protocol: str = DEFAULT_PROTOCOL, metric_weights: dict = None):
    """Full, reproducible selection record for one protocol (JSON-serialisable)."""
    metrics = load_metrics(protocol=protocol)
    scores = compute_emsi_scores(metrics, metric_weights)
    best = {p: max(ms, key=ms.get) for p, ms in scores.items()}
    arm = PROTOCOL_ALIASES[protocol]
    report = {"protocol": arm, "protocol_label": mp.PROTOCOL_LABELS[arm],
              "metric_weights": metric_weights or DEFAULT_METRIC_WEIGHTS,
              "synthetic_data_notice": "Metrics come from synthetic data; this is not external or real-world validation.",
              "properties": {}}
    for prop, ms in scores.items():
        winner = best[prop]
        r2s = {m: metrics[m][prop]["R2"] for m in metrics}
        runner = sorted((m for m in r2s if m != winner), key=lambda m: -r2s[m])[0]
        sd = metrics[winner][prop].get("R2_std")
        lead = r2s[winner] - r2s[runner]
        entry = {"selected_model": winner,
                 "emsi_scores": ms,
                 "winner_R2": r2s[winner], "winner_MAE": metrics[winner][prop]["MAE"],
                 "winner_RMSE": metrics[winner][prop]["RMSE"],
                 "reliability_label": (mp.reliability_label(r2s[winner]) if arm != mp.PROTOCOL_ORIGINAL
                                      else "N/A (leakage-prone protocol; do not use)"),
                 "runner_up_by_R2": runner, "R2_lead_over_runner_up": lead}
        if sd is not None:
            entry["winner_R2_SD_over_repeats"] = sd
            entry["tie_within_1SD"] = bool(abs(lead) < max(sd, 1e-12))
        report["properties"][prop] = entry
    mean_r2 = {m: float(np.mean([metrics[m][p]["R2"] for p in metrics[m]])) for m in metrics}
    report["mean_R2_across_properties"] = mean_r2
    report["best_single_model_by_mean_R2"] = max(mean_r2, key=mean_r2.get)
    return report


def write_selection_reports(out_dir: str = "outputs/grouped_validation"):
    """Writes NEW files only; never touches model_metrics.json / best_model.txt."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    paths = {}
    for proto, fname in [("grouped", "emsi_selection_grouped.json"),
                         ("grouped_logo", "emsi_selection_grouped_logo.json"),
                         ("random_split_historical", "emsi_selection_random_split_historical.json")]:
        p = Path(out_dir) / fname
        p.write_text(json.dumps(selection_report(proto), indent=2))
        paths[proto] = str(p)
    return paths


if __name__ == "__main__":
    for proto in ("random_split_historical", "grouped", "grouped_logo"):
        rep = selection_report(proto)
        print(f"\n=== {rep['protocol_label']} ===")
        for prop, e in rep["properties"].items():
            tie = " [TIE within 1 SD]" if e.get("tie_within_1SD") else ""
            print(f"{prop:28s} -> {e['selected_model']:17s} R2={e['winner_R2']:.3f} "
                  f"({e['reliability_label']}){tie}")
        print("best single model by mean R2:", rep["best_single_model_by_mean_R2"])
    if "--write" in sys.argv:
        print("\nwrote:", write_selection_reports())
