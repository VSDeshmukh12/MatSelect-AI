"""
Run the v2 grouped validation + nested tuning + conformal-interval evaluation.

Reads  data/materials_dataset.csv (read-only; SHA-256 checked before and after).
Writes ONLY into outputs/v2_validation/  (new directory; no original file is touched, no model is saved here).

  python src/run_validation_v2.py                # run everything (resumable: finished folds are cached)
  python src/run_validation_v2.py --aggregate    # only rebuild the summary files from the cache
  python src/run_validation_v2.py --quick        # tiny smoke run into outputs/v2_validation_quick/
  PYTHONPATH=src is recommended so that parallel workers can import this package.

Wall time on 2 CPU cores: roughly 1-1.5 h for the full run (the original MLP dominates).
"""
import argparse
import hashlib
import json
import os
import pickle
import platform
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validation_v2_core as core  # noqa: E402
from preprocess_grouped import GROUP_COL, TARGET_COLS, load_raw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "materials_dataset.csv"
GRADE_SEEDS = [42, 43, 44, 45, 46]
RANDOM_SEEDS = [42, 43, 44]
NESTED_SEEDS = [42, 43]
CONF_DEFAULTS = {"RandomForest", "GradientBoosting", "ExtraTrees", "Ridge"}
BAND_FAMILIES = {"RandomForest", "RandomForest_tuned"}
BOOT_B = 1000


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def plan(quick=False):
    """List of (protocol, family, seed) jobs."""
    gs = GRADE_SEEDS[:1] if quick else GRADE_SEEDS
    rs = RANDOM_SEEDS[:1] if quick else RANDOM_SEEDS
    ns = NESTED_SEEDS[:1] if quick else NESTED_SEEDS
    jobs = []
    for fam in core.DEFAULT_FAMILIES:
        for s in rs:
            jobs.append(("random_6fold", fam, s))
        for s in gs:
            jobs.append(("grade_6fold", fam, s))
        if not quick:
            jobs.append(("grade_LOGO", fam, 42))
        jobs.append(("category_LOCO_nocat", fam, 42))
        jobs.append(("category_LOCO_unkcat", fam, 42))
    for fam in core.TUNED_FAMILIES:
        for s in ns:
            jobs.append(("grade_6fold", fam, s))
        jobs.append(("category_LOCO_nocat", fam, 42))
    if quick:
        jobs = [j for j in jobs if j[1] in ("Ridge", "Ridge_tuned", "MeanBaseline", "ExtraTrees", "ExtraTrees_tuned")]
    return sorted(set(jobs))


def flags(protocol, family, seed):
    conf = family in core.TUNED_FAMILIES or (
        family in CONF_DEFAULTS and ((protocol == "grade_6fold" and seed in NESTED_SEEDS)
                                     or protocol == "category_LOCO_nocat"))
    band = family in BAND_FAMILIES and protocol in ("random_6fold", "grade_6fold", "category_LOCO_nocat")
    return conf, band


def key(protocol, family, seed, fold):
    return f"{protocol}__{family}__s{seed}__f{fold:02d}.pkl"


def cost_rank(job):
    return {"ANN_MLP": 0, "GradientBoosting_tuned": 1, "RandomForest_tuned": 2, "ANN_MLP_scaledY_tuned": 3}.get(job[1], 9)


def run_one(cache, protocol, family, seed, fold, tr, te, conf, band):
    f = Path(cache) / key(protocol, family, seed, fold)
    if f.exists():
        return str(f)
    warnings.filterwarnings("ignore")
    df = load_raw(str(DATA))
    t0 = time.time()
    res = core.run_outer_fold(df, protocol, family, seed, fold, tr, te, conf, band)
    res["seconds"] = time.time() - t0
    tmp = f.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(res, fh)
    os.replace(tmp, f)
    with open(Path(cache) / "progress.log", "a") as lg:
        lg.write(f"{time.strftime('%H:%M:%S')} {f.name} {res['seconds']:.1f}s\n")
    return str(f)


def run_all(out, quick, n_jobs):
    cache = out / "_cache"
    cache.mkdir(parents=True, exist_ok=True)
    df = load_raw(str(DATA))
    tasks = []
    for job in sorted(plan(quick), key=cost_rank):
        protocol, family, seed = job
        conf, band = flags(protocol, family, seed)
        for fold, tr, te, _ in core.outer_folds(df, protocol, seed):
            if not (cache / key(protocol, family, seed, fold)).exists():
                tasks.append((protocol, family, seed, fold, tr, te, conf, band))
    print(f"{len(tasks)} outer-fold tasks to run", flush=True)
    t0 = time.time()
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(run_one)(str(cache), *t) for t in tasks)
    print(f"finished in {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------
def load_cache(out, protocol, family, seed):
    folds = []
    for f in sorted((out / "_cache").glob(f"{protocol}__{family}__s{seed}__f*.pkl")):
        with open(f, "rb") as fh:
            folds.append(pickle.load(fh))
    return folds


def assemble(df, folds, keys=("pred", "lo", "hi", "band_lo", "band_hi")):
    n, T = len(df), len(TARGET_COLS)
    arrs = {k: np.full((n, T), np.nan) for k in keys if k in folds[0]}
    for fo in folds:
        for k in arrs:
            arrs[k][fo["te"]] = fo[k]
    assert not np.isnan(arrs["pred"]).any(), "some rows were never predicted"
    return arrs


def aggregate(out, quick=False):
    df = load_raw(str(DATA))
    y = df[TARGET_COLS].values
    groups, cats = df[GROUP_COL].values, df[core.CAT_COL].values
    boot = core.grade_bootstrap_indices(groups, 200 if quick else BOOT_B, seed=0)
    summary = {"protocols": {}, "families": {}}
    oof_store = {}
    jobs = plan(quick)
    for protocol in core.PROTOCOLS:
        pj = [j for j in jobs if j[0] == protocol]
        if not pj:
            continue
        summary["protocols"][protocol] = {"label": core.PROTOCOLS[protocol]["label"], "results": {}}
        for family in sorted({j[1] for j in pj}, key=lambda f: (f not in core.DEFAULT_FAMILIES, f)):
            seeds = sorted(j[2] for j in pj if j[1] == family)
            per_seed, conf_seeds, band_seeds, chosen = [], [], [], []
            for s in seeds:
                folds = load_cache(out, protocol, family, s)
                if not folds:
                    continue
                a = assemble(df, folds)
                oof_store[f"{protocol}|{family}|{s}|pred"] = a["pred"]
                pm = core.point_metrics(y, a["pred"])
                fold_r2 = [core.r2_cols(y[fo["te"]], fo["pred"]).tolist() for fo in folds]
                per_seed.append({"seed": s, "pooled": pm, "fold_R2": fold_r2})
                for fo in folds:
                    chosen.append({"seed": s, "fold": fo["fold"], "best_index": fo["best_index"],
                                   "params": fo["params"], "inner_scores": fo["inner_scores"],
                                   "n_train": fo["n_train"]})
                if "lo" in a:
                    oof_store[f"{protocol}|{family}|{s}|lo"] = a["lo"]
                    oof_store[f"{protocol}|{family}|{s}|hi"] = a["hi"]
                    cs = core.coverage_summary(y, a["lo"], a["hi"], groups, cats)
                    cs["seed"] = s
                    cs["q_per_fold"] = [np.asarray(fo["q"]).tolist() for fo in folds]
                    conf_seeds.append(cs)
                if "band_lo" in a:
                    bs = core.coverage_summary(y, a["band_lo"], a["band_hi"], groups, cats)
                    bs["seed"] = s
                    band_seeds.append(bs)
            if not per_seed:
                continue
            res = {"seeds": [p["seed"] for p in per_seed], "per_seed_pooled": [p["pooled"] for p in per_seed],
                   "summary": {}, "fold_R2_mean": {}, "fold_R2_min": {}, "ci_R2_seed0": {},
                   "chosen_hyperparameters": chosen}
            fr = np.array([r for p in per_seed for r in p["fold_R2"]])
            for i, t in enumerate(TARGET_COLS):
                res["summary"][t] = {k: {"mean": float(np.mean([p["pooled"][t][k] for p in per_seed])),
                                         "std": float(np.std([p["pooled"][t][k] for p in per_seed]))}
                                     for k in ("R2", "MAE", "RMSE")}
                res["fold_R2_mean"][t], res["fold_R2_min"][t] = float(fr[:, i].mean()), float(fr[:, i].min())
            first = oof_store[f"{protocol}|{family}|{per_seed[0]['seed']}|pred"]
            br = core.bootstrap_r2(y, first, boot)
            for i, t in enumerate(TARGET_COLS):
                lo, hi = np.nanpercentile(br[:, i], [2.5, 97.5])
                res["ci_R2_seed0"][t] = [float(lo), float(hi)]
            if conf_seeds:
                res["conformal_90"] = {"n_seeds": len(conf_seeds), "per_seed": conf_seeds,
                                       "coverage_mean": np.mean([c["coverage"] for c in conf_seeds], axis=0).tolist(),
                                       "mean_width": np.mean([c["mean_width"] for c in conf_seeds], axis=0).tolist(),
                                       "width_over_target_sd": np.mean([c["width_over_target_sd"] for c in conf_seeds], axis=0).tolist(),
                                       "per_grade_coverage_min": np.mean([c["per_grade_coverage_min"] for c in conf_seeds], axis=0).tolist(),
                                       "share_grades_cov_ge_0.8": np.mean([c["share_grades_cov_ge_0.8"] for c in conf_seeds], axis=0).tolist()}
            if band_seeds:
                res["rf_tree_band_5_95"] = {"n_seeds": len(band_seeds),
                                            "coverage_mean": np.mean([c["coverage"] for c in band_seeds], axis=0).tolist(),
                                            "mean_width": np.mean([c["mean_width"] for c in band_seeds], axis=0).tolist()}
            summary["protocols"][protocol]["results"][family] = res
    # paired grade-bootstrap win probabilities between model families (grade_6fold, seed 42)
    summary["paired_bootstrap_grade_6fold_seed42"] = paired_wins(y, oof_store, boot)
    summary["paired_tuned_vs_default"] = paired_tuned_vs_default(y, oof_store, boot)
    return summary, oof_store


TUNED_PAIRS = [("RandomForest", "RandomForest_tuned"), ("GradientBoosting", "GradientBoosting_tuned"),
               ("ExtraTrees", "ExtraTrees_tuned"), ("ANN_MLP", "ANN_MLP_scaledY_tuned"), ("Ridge", "Ridge_tuned")]


def paired_tuned_vs_default(y, oof, boot, seed=42):
    """Share of grade-bootstrap resamples in which the nested-TUNED model has a higher R2 than its original-configuration
    counterpart (same outer folds, same resampled grades).  0.5 = no difference; >=0.95 would be 'clearly better'."""
    out = {}
    for proto in ("grade_6fold", "category_LOCO_nocat"):
        for d, t in TUNED_PAIRS:
            kd, kt = f"{proto}|{d}|{seed}|pred", f"{proto}|{t}|{seed}|pred"
            if kd in oof and kt in oof:
                rd, rt = core.bootstrap_r2(y, oof[kd], boot), core.bootstrap_r2(y, oof[kt], boot)
                out.setdefault(proto, {})[f"{t} vs {d}"] = {
                    tg: {"win_prob_tuned": float((rt[:, i] > rd[:, i]).mean()),
                         "delta_R2": float(np.nanmean(rt[:, i] - rd[:, i]))} for i, tg in enumerate(TARGET_COLS)}
    return out


def paired_wins(y, oof, boot, protocol="grade_6fold", seed=42):
    fams = [f for f in core.MODEL_FAMILIES_FOR_SELECTION if f"{protocol}|{f}|{seed}|pred" in oof]
    r2 = {f: core.bootstrap_r2(y, oof[f"{protocol}|{f}|{seed}|pred"], boot) for f in fams}
    out = {}
    for a in fams:
        for b in fams:
            if a < b:
                out[f"{a} vs {b}"] = {t: float((r2[a][:, i] > r2[b][:, i]).mean()) for i, t in enumerate(TARGET_COLS)}
    return {"note": "share of grade-bootstrap resamples (B draws) in which the FIRST model has higher R2 than the second; "
                    "0.5 = indistinguishable.", "pairs": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=2)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    out = ROOT / ("outputs/v2_validation_quick" if args.quick else "outputs/v2_validation")
    out.mkdir(parents=True, exist_ok=True)
    h0 = sha256(DATA)
    env = {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
           "pandas": pd.__version__, "joblib": joblib.__version__, "dataset_sha256": h0,
           "n_rows": 1000, "n_grades": 24, "alpha": core.ALPHA, "grade_seeds": GRADE_SEEDS,
           "random_seeds": RANDOM_SEEDS, "nested_seeds": NESTED_SEEDS, "bootstrap_B": BOOT_B}
    print("ENV", json.dumps(env), flush=True)
    if not args.aggregate:
        run_all(out, args.quick, args.n_jobs)
    summary, oof = aggregate(out, args.quick)
    assert sha256(DATA) == h0, "dataset changed during the run!"
    summary["env"] = env
    (out / "validation_summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(out / "oof_predictions.npz", **oof)
    print("wrote", out / "validation_summary.json", flush=True)


if __name__ == "__main__":
    main()
