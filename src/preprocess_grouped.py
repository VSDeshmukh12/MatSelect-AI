"""
Leakage-safe preprocessing for grade-wise (grouped) validation.  Phase 1.

This module is NEW and does not modify src/preprocess.py. It reuses the
original column definitions (CATEGORICAL_COLS, TARGET_COLS, feature list) so
the feature space is identical to the original pipeline.

Rules enforced here:
  * Encoders and scaler are fit on TRAIN rows only (`fit_preprocessor`).
  * Held-out rows are only ever passed through `transform` (never `fit`).
  * Categories seen only in held-out rows are encoded as -1 (never "learned").
  * Splits are made on `Material_Name` (the grade), so no grade is in both
    train and test (`assert_no_group_overlap` raises if that ever happens).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import CATEGORICAL_COLS, TARGET_COLS  # noqa: E402  (original, unchanged)

GROUP_COL = "Material_Name"
UNKNOWN_CODE = -1

FEATURE_COLS = [
    "Material_Category", "Density_g_cm3", "Melting_Point_C",
    "Max_Service_Temp_C", "Cost_USD_per_kg", "Corrosion_Resistance",
    "Machinability_Index_1to10", "Sustainability_Score_0to100", "Recyclability",
]  # same list as preprocess.build_feature_matrix


def load_raw(path: str = "data/materials_dataset.csv") -> pd.DataFrame:
    return pd.read_csv(path)


class FoldPreprocessor:
    """Encoders + scaler fit on one training fold only."""

    def __init__(self, encoders, scaler, feature_cols):
        self.encoders = encoders
        self.scaler = scaler
        self.feature_cols = feature_cols
        self.n_unseen_ = 0  # unseen category values encountered at transform time

    def _encode(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.feature_cols].copy()
        for col, enc in self.encoders.items():
            codes = enc.transform(X[[col]]).ravel()
            self.n_unseen_ += int((codes == UNKNOWN_CODE).sum())
            X[col] = codes
        return X

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(self._encode(df))


def fit_preprocessor(train_df: pd.DataFrame) -> FoldPreprocessor:
    """Fit encoders and scaler using ONLY `train_df`."""
    encoders = {}
    for col in CATEGORICAL_COLS:
        # OrdinalEncoder with sorted categories == LabelEncoder's integer mapping,
        # but tolerates categories absent from training.
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=UNKNOWN_CODE)
        enc.fit(train_df[[col]])
        encoders[col] = enc
    tmp = train_df[FEATURE_COLS].copy()
    for col, enc in encoders.items():
        tmp[col] = enc.transform(tmp[[col]]).ravel()
    scaler = StandardScaler().fit(tmp)
    return FoldPreprocessor(encoders, scaler, FEATURE_COLS)


def grouped_partitions(groups: pd.Series, n_folds: int, seed: int):
    """Partition UNIQUE grades into `n_folds` disjoint sets (shuffled by seed).
    Returns list of arrays of grade names. n_folds == n_grades -> leave-one-grade-out."""
    uniq = np.array(sorted(groups.unique()))
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    return [np.array(sorted(a)) for a in np.array_split(uniq, n_folds)]


def grouped_splits(df: pd.DataFrame, n_folds: int, seed: int):
    """Yield (train_idx, test_idx, held_out_grades) with disjoint grades."""
    for held in grouped_partitions(df[GROUP_COL], n_folds, seed):
        te_mask = df[GROUP_COL].isin(held).values
        tr, te = np.where(~te_mask)[0], np.where(te_mask)[0]
        assert_no_group_overlap(df, tr, te)
        yield tr, te, held


def row_splits(df: pd.DataFrame, n_folds: int, seed: int):
    """Row-wise random K-fold (comparison arm; same harness, same fold count)."""
    from sklearn.model_selection import KFold
    for tr, te in KFold(n_folds, shuffle=True, random_state=seed).split(df):
        yield tr, te, None


def assert_no_group_overlap(df: pd.DataFrame, train_idx, test_idx):
    g_tr = set(df.iloc[train_idx][GROUP_COL])
    g_te = set(df.iloc[test_idx][GROUP_COL])
    overlap = g_tr & g_te
    if overlap:
        raise AssertionError(f"Grade leakage: {sorted(overlap)} in both train and test")
    if set(train_idx) & set(test_idx):
        raise AssertionError("Row index appears in both train and test")
