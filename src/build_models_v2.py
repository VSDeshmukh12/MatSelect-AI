"""
Fit and save the IMPROVED (v2) models into models_v2/  -- never into models/ (the original artifacts stay untouched).

For each tuned family the hyper-parameters are chosen by the SAME inner grouped CV used in the nested validation
(whole grades held out), the model is refit on all 1000 rows, and the grade-grouped conformal quantile q (90 %) is
computed from the inner out-of-fold residuals (every residual comes from a model that never saw that grade).

IMPORTANT: a model fit on all rows has no held-out score of its own.  Its expected accuracy on UNSEEN grades is the
NESTED grade-wise estimate in outputs/v2_validation/validation_summary.json (v2_manifest.json links to it).
Those numbers come from synthetic data and are not external or real-world validation.

  python src/build_models_v2.py            # fits (about 2-3 min) and writes models_v2/*.joblib + v2_manifest.json
Pickles are version-specific (scikit-learn).  If they do not load in your environment run this script again; it
rebuilds everything deterministically from data/materials_dataset.csv (random_state fixed).
"""
import hashlib
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validation_v2_core as core  # noqa: E402
from preprocess_grouped import FEATURE_COLS, TARGET_COLS, fit_preprocessor, load_raw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models_v2"
DATA = ROOT / "data" / "materials_dataset.csv"
SEED = 42


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fit_family(df, family):
    spec = core.FAMILIES[family]
    base, grid = spec["base"], spec["grid"]
    y = df[TARGET_COLS].values
    folds = core.inner_folds(df, "grade", SEED + 1000)
    scores, oofs = [], []
    for params in grid:
        oof = np.full(y.shape, np.nan)
        for itr, ite in folds:
            _, _, (pred,) = core.fit_predict(df.iloc[itr], [df.iloc[ite]], base, params, True, SEED)
            oof[ite] = pred
        scores.append(core.selection_score(y, oof))
        oofs.append(oof)
    best = int(np.argmax(scores))
    est, prep, _ = core.fit_predict(df, [df.iloc[:1]], base, grid[best], True, SEED)
    q = core.conformal_q(np.abs(y - oofs[best]))
    bundle = {"family": family, "params": {k: list(v) if isinstance(v, tuple) else v for k, v in grid[best].items()},
              "estimator": est, "encoders": prep.encoders, "scaler": prep.scaler, "feature_cols": FEATURE_COLS,
              "target_cols": TARGET_COLS, "conformal_q_90_gradewise": q, "alpha": core.ALPHA,
              "inner_scores": scores, "sklearn_version": sklearn.__version__,
              "note": ("Fit on all 1000 synthetic rows. Expected accuracy on UNSEEN grades = nested grade-wise CV in "
                       "outputs/v2_validation/validation_summary.json. Intervals: grade-grouped conformal, 90% nominal, "
                       "no guarantee for unseen categories or for real materials.")}
    return bundle


def main():
    warnings.filterwarnings("ignore")
    OUT.mkdir(exist_ok=True)
    h0 = sha(DATA)
    df = load_raw(str(DATA))
    manifest = {"sklearn_version": sklearn.__version__, "dataset_sha256": h0, "seed": SEED, "bundles": {}}
    for fam in core.TUNED_FAMILIES:
        b = fit_family(df, fam)
        p = OUT / f"{fam}.joblib"
        joblib.dump(b, p, compress=3)
        manifest["bundles"][fam] = {"file": p.name, "sha256": sha(p), "chosen_params": b["params"],
                                    "conformal_q_90_gradewise": dict(zip(TARGET_COLS, map(float, b["conformal_q_90_gradewise"])))}
        print(fam, b["params"], flush=True)
    assert sha(DATA) == h0
    (OUT / "v2_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
