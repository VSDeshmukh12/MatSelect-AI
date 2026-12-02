"""
Leakage tests for Phase 1 grade-wise validation.
Run from project root:  python -m pytest tests/test_grouped_validation.py -v
(or: python tests/test_grouped_validation.py  -- plain-assert fallback runner)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import preprocess as orig  # noqa: E402
import preprocess_grouped as pg  # noqa: E402
from validate_grouped import make_model  # noqa: E402

DF = pg.load_raw(str(ROOT / "data/materials_dataset.csv"))


def test_feature_list_matches_original():
    enc, _ = orig.encode_categoricals(DF)
    _, _, orig_cols = orig.build_feature_matrix(enc)
    assert pg.FEATURE_COLS == orig_cols


def test_no_grade_overlap_every_fold_and_seed():
    for n_folds in (6, 24):
        for seed in (42, 43, 44, 45, 46):
            seen_test = []
            for tr, te, held in pg.grouped_splits(DF, n_folds, seed):
                g_tr, g_te = set(DF.iloc[tr].Material_Name), set(DF.iloc[te].Material_Name)
                assert not (g_tr & g_te)
                assert g_te == set(held)
                assert len(tr) + len(te) == len(DF)
                seen_test.extend(te.tolist())
            assert sorted(seen_test) == list(range(len(DF)))  # each row tested exactly once


def test_overlap_guard_raises():
    tr = np.arange(0, 800)
    te = np.arange(800, 1000)
    try:
        pg.assert_no_group_overlap(DF, tr, te)  # random-order rows: grades overlap
    except AssertionError:
        return
    raise AssertionError("guard failed to detect grade leakage")


def test_scaler_and_encoders_fit_on_train_only():
    tr, te, held = next(iter(pg.grouped_splits(DF, 6, 42)))
    train_df, test_df = DF.iloc[tr], DF.iloc[te]
    prep = pg.fit_preprocessor(train_df)
    tmp = train_df[pg.FEATURE_COLS].copy()
    for c, e in prep.encoders.items():
        tmp[c] = e.transform(tmp[[c]]).ravel()
    assert np.allclose(prep.scaler.mean_, tmp.mean().values)         # train mean
    full = DF[pg.FEATURE_COLS].copy()
    for c in pg.CATEGORICAL_COLS:
        full[c] = pd.factorize(full[c], sort=True)[0]
    assert not np.allclose(prep.scaler.mean_, full.mean().values)    # != full-data mean
    assert prep.scaler.n_samples_seen_ == len(train_df)


def test_unseen_category_is_not_learned():
    tr = DF[DF.Material_Category != "Ceramic"]
    te = DF[DF.Material_Category == "Ceramic"]
    prep = pg.fit_preprocessor(tr)
    assert "Ceramic" not in prep.encoders["Material_Category"].categories_[0]
    X = prep.transform(te)
    assert prep.n_unseen_ == len(te)  # every held-out ceramic row mapped to the unknown code
    assert np.isfinite(X).all()


def test_heldout_rows_cannot_influence_fit():
    """Corrupt held-out rows (features AND targets) -> everything fit on train is bit-identical."""
    tr, te, _ = next(iter(pg.grouped_splits(DF, 6, 42)))
    probe = DF.iloc[tr[:50]]

    def fit_and_predict(frame):
        train_df = frame.iloc[tr]
        prep = pg.fit_preprocessor(train_df)
        m = make_model("RandomForest").fit(prep.transform(train_df), train_df[pg.TARGET_COLS].values)
        return prep.scaler.mean_.copy(), prep.scaler.scale_.copy(), m.predict(prep.transform(probe))

    base = fit_and_predict(DF)
    bad = DF.copy()
    num = [c for c in pg.FEATURE_COLS + pg.TARGET_COLS if pd.api.types.is_numeric_dtype(bad[c])]
    bad.iloc[te, [bad.columns.get_loc(c) for c in num]] = 1e9
    bad.iloc[te, bad.columns.get_loc("Material_Category")] = "NEW_CATEGORY"
    alt = fit_and_predict(bad)
    for a, b in zip(base, alt):
        assert np.array_equal(a, b)


def test_original_files_untouched():
    """Compares against the SHA-256 manifest taken before any change (if present)."""
    import hashlib
    man = Path("/home/claude/original_sha256.txt")
    if not man.exists():
        return
    bad = []
    for line in man.read_text().splitlines():
        h, p = line.split("  ", 1)
        f = ROOT / p
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != h:
            bad.append(p)
    assert not bad, bad


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", name, repr(e))
    sys.exit(1 if fails else 0)
