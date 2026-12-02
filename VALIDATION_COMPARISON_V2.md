# Validation comparison (v2)

Generated from `outputs/v2_validation/validation_summary.json` (SHA-256 `3cab39640190e1082e9c6293d1188784c75cea4081bdafd539e1313a503022a2`), scikit-learn 1.8.0. Synthetic data; none of this is external or real-world validation. R2 = mean over seeds; brackets = 95% grade-bootstrap CI (first seed).

## Random 6-fold (leaky)

| Model | Seeds | Tensile | Yield | Hardness | Fatigue | Thermal cond. |
|---|---|---|---|---|---|---|
| ANN_MLP | 3 | 0.93 [0.87, 0.96] | 0.91 [0.83, 0.95] | 0.99 [0.89, 1.00] | 0.92 [0.84, 0.95] | 0.99 [0.98, 1.00] |
| ExtraTrees | 3 | 0.94 [0.90, 0.97] | 0.92 [0.84, 0.96] | 1.00 [0.94, 1.00] | 0.94 [0.88, 0.96] | 0.99 [0.98, 1.00] |
| GradientBoosting | 3 | 0.93 [0.87, 0.97] | 0.92 [0.83, 0.96] | 1.00 [0.93, 1.00] | 0.93 [0.86, 0.96] | 0.99 [0.97, 1.00] |
| MeanBaseline | 3 | -0.00 [-0.25, -0.00] | -0.00 [-0.27, -0.00] | -0.00 [-5.57, -0.00] | -0.00 [-0.28, -0.00] | -0.00 [-0.48, -0.00] |
| RandomForest | 3 | 0.94 [0.89, 0.97] | 0.92 [0.83, 0.96] | 1.00 [0.92, 1.00] | 0.93 [0.88, 0.96] | 0.99 [0.98, 1.00] |
| Ridge | 3 | 0.80 [0.66, 0.87] | 0.76 [0.53, 0.87] | 0.86 [-1.23, 0.92] | 0.79 [0.64, 0.86] | 0.49 [-0.23, 0.65] |

## Grade-wise 6-fold

| Model | Seeds | Tensile | Yield | Hardness | Fatigue | Thermal cond. |
|---|---|---|---|---|---|---|
| ANN_MLP | 5 | 0.35 [-0.03, 0.65] | 0.18 [-0.38, 0.57] | 0.65 [-4.07, 0.89] | 0.44 [0.05, 0.71] | -0.10 [-1.25, 0.10] |
| ExtraTrees | 5 | 0.50 [0.05, 0.77] | 0.37 [-0.12, 0.55] | 0.67 [0.05, 0.97] | 0.54 [0.04, 0.76] | 0.21 [-0.25, 0.49] |
| GradientBoosting | 5 | 0.46 [0.14, 0.72] | 0.40 [-0.05, 0.69] | 0.71 [0.28, 0.96] | 0.54 [0.22, 0.78] | 0.05 [-0.54, 0.49] |
| MeanBaseline | 5 | -0.10 [-0.44, -0.11] | -0.09 [-0.41, -0.07] | -0.10 [-5.74, -0.03] | -0.09 [-0.42, -0.08] | -0.07 [-0.54, -0.02] |
| RandomForest | 5 | 0.34 [-0.13, 0.75] | 0.23 [-0.31, 0.65] | 0.70 [0.10, 0.98] | 0.42 [-0.23, 0.74] | 0.07 [-0.65, 0.44] |
| Ridge | 5 | 0.52 [0.21, 0.70] | 0.43 [-0.22, 0.73] | 0.37 [-8.99, 0.73] | 0.55 [0.23, 0.73] | -0.51 [-1.41, 0.15] |
| ANN_MLP_scaledY_tuned | 2 | 0.52 [0.20, 0.74] | 0.31 [-0.16, 0.58] | 0.49 [-5.22, 0.83] | 0.47 [0.12, 0.68] | -0.28 [-1.23, 0.07] |
| ExtraTrees_tuned | 2 | 0.47 [0.07, 0.74] | 0.34 [-0.12, 0.50] | 0.67 [-0.05, 0.97] | 0.47 [-0.00, 0.73] | 0.26 [-0.24, 0.52] |
| GradientBoosting_tuned | 2 | 0.50 [0.24, 0.74] | 0.49 [0.03, 0.69] | 0.72 [0.27, 0.98] | 0.53 [0.29, 0.76] | 0.03 [-0.43, 0.41] |
| RandomForest_tuned | 2 | 0.49 [0.17, 0.72] | 0.44 [0.03, 0.58] | 0.70 [0.20, 0.97] | 0.46 [0.08, 0.72] | 0.27 [0.03, 0.59] |
| Ridge_tuned | 2 | 0.58 [0.29, 0.76] | 0.45 [-0.15, 0.60] | 0.51 [-1.63, 0.82] | 0.57 [0.24, 0.72] | -0.32 [-1.11, 0.17] |

## Grade-wise LOGO

| Model | Seeds | Tensile | Yield | Hardness | Fatigue | Thermal cond. |
|---|---|---|---|---|---|---|
| ANN_MLP | 1 | 0.38 [-0.08, 0.61] | 0.18 [-0.38, 0.50] | 0.60 [-6.95, 0.88] | 0.44 [-0.06, 0.67] | -0.08 [-0.87, 0.19] |
| ExtraTrees | 1 | 0.58 [0.22, 0.79] | 0.40 [0.00, 0.57] | 0.68 [0.03, 0.97] | 0.60 [0.26, 0.77] | 0.24 [-0.31, 0.48] |
| GradientBoosting | 1 | 0.57 [0.29, 0.75] | 0.51 [0.12, 0.69] | 0.75 [0.40, 0.97] | 0.65 [0.35, 0.81] | 0.16 [-0.49, 0.47] |
| MeanBaseline | 1 | -0.09 [-0.37, -0.09] | -0.09 [-0.39, -0.08] | -0.09 [-6.10, -0.09] | -0.09 [-0.40, -0.09] | -0.08 [-0.61, -0.07] |
| RandomForest | 1 | 0.59 [0.29, 0.75] | 0.36 [-0.29, 0.63] | 0.69 [0.00, 0.97] | 0.57 [0.23, 0.77] | 0.28 [-0.12, 0.77] |
| Ridge | 1 | 0.58 [0.24, 0.74] | 0.47 [-0.23, 0.74] | 0.45 [-10.20, 0.72] | 0.58 [0.25, 0.75] | -0.25 [-1.61, 0.08] |

## Leave-category-out (no category feature)

| Model | Seeds | Tensile | Yield | Hardness | Fatigue | Thermal cond. |
|---|---|---|---|---|---|---|
| ANN_MLP | 1 | -4.46 [-13.57, -0.50] | -4.48 [-15.10, -0.67] | 0.32 [-2.17, 0.49] | -3.01 [-8.56, -0.29] | -1.16 [-7.36, -0.33] |
| ExtraTrees | 1 | -0.06 [-0.85, 0.33] | -0.10 [-0.94, 0.29] | -0.02 [-1.69, 0.09] | 0.25 [-0.32, 0.55] | -0.27 [-2.66, 0.05] |
| GradientBoosting | 1 | -0.06 [-0.75, 0.31] | -0.63 [-1.90, -0.23] | 0.10 [-0.17, 0.29] | 0.26 [-0.31, 0.54] | -1.25 [-8.35, 0.34] |
| MeanBaseline | 1 | -0.37 [-0.82, -0.27] | -0.27 [-0.81, -0.21] | -0.30 [-8.32, -0.23] | -0.34 [-0.81, -0.25] | -0.21 [-1.04, -0.16] |
| RandomForest | 1 | -0.35 [-1.22, 0.16] | -0.62 [-1.70, -0.05] | 0.11 [-0.11, 0.29] | 0.06 [-0.80, 0.48] | -1.29 [-9.05, 0.32] |
| Ridge | 1 | 0.45 [0.11, 0.60] | 0.49 [-0.09, 0.73] | 0.02 [-9.86, 0.18] | 0.35 [-0.41, 0.69] | -3.27 [-15.39, -0.54] |
| ANN_MLP_scaledY_tuned | 1 | -1.39 [-5.27, 0.20] | -0.57 [-2.72, 0.14] | -0.13 [-8.95, 0.11] | -0.95 [-3.81, 0.37] | -1.42 [-8.05, -0.41] |
| ExtraTrees_tuned | 1 | -0.10 [-0.94, 0.30] | -0.13 [-1.10, 0.27] | -0.02 [-2.01, 0.08] | 0.21 [-0.44, 0.50] | -0.29 [-2.64, 0.04] |
| GradientBoosting_tuned | 1 | -0.27 [-1.07, 0.10] | -0.38 [-1.22, -0.07] | 0.10 [-0.19, 0.29] | 0.08 [-0.70, 0.44] | -1.19 [-8.65, 0.37] |
| RandomForest_tuned | 1 | -0.44 [-1.34, 0.05] | -0.53 [-1.51, -0.08] | 0.08 [-0.19, 0.30] | -0.01 [-0.81, 0.38] | -0.36 [-3.88, 0.18] |
| Ridge_tuned | 1 | 0.18 [-0.64, 0.52] | 0.43 [-0.23, 0.70] | 0.01 [-5.39, 0.11] | 0.22 [-0.80, 0.67] | -1.60 [-7.70, -0.26] |

## Leave-category-out (category=unknown)

| Model | Seeds | Tensile | Yield | Hardness | Fatigue | Thermal cond. |
|---|---|---|---|---|---|---|
| ANN_MLP | 1 | -5.76 [-13.72, -2.60] | -5.91 [-18.37, -1.86] | 0.05 [-16.21, 0.22] | -4.66 [-11.62, -1.74] | 0.05 [-1.85, 0.40] |
| ExtraTrees | 1 | 0.03 [-0.61, 0.26] | 0.02 [-0.72, 0.25] | -0.13 [-6.67, -0.04] | 0.29 [-0.20, 0.48] | 0.04 [-1.21, 0.22] |
| GradientBoosting | 1 | 0.01 [-0.58, 0.32] | -0.51 [-1.67, -0.19] | 0.03 [-3.20, 0.14] | 0.29 [-0.24, 0.54] | -1.26 [-8.56, 0.31] |
| MeanBaseline | 1 | -0.37 [-0.82, -0.27] | -0.27 [-0.81, -0.21] | -0.30 [-8.32, -0.23] | -0.34 [-0.81, -0.25] | -0.21 [-1.04, -0.16] |
| RandomForest | 1 | -0.50 [-1.25, -0.08] | -0.52 [-1.30, -0.21] | -0.03 [-6.07, 0.09] | 0.08 [-0.60, 0.40] | -1.29 [-9.02, 0.33] |
| Ridge | 1 | 0.36 [-0.29, 0.60] | 0.33 [-0.75, 0.68] | -0.15 [-17.44, 0.06] | 0.22 [-0.78, 0.64] | -2.62 [-13.44, -0.01] |

## Headline: historical vs grade-wise vs tuned

| Property | Historical random-split R2 (best, leaky) | Grade-wise best original | Grade-wise best tuned | Change | Mean baseline |
|---|---|---|---|---|---|
| Tensile_Strength_MPa | 0.949 | 0.460 (GradientBoosting) | 0.518 (ANN_MLP_scaledY_tuned) | +0.058 | -0.099 |
| Yield_Strength_MPa | 0.934 | 0.396 (GradientBoosting) | 0.489 (GradientBoosting_tuned) | +0.093 | -0.093 |
| Hardness_HB | 0.996 | 0.710 (GradientBoosting) | 0.717 (GradientBoosting_tuned) | +0.007 | -0.100 |
| Fatigue_Strength_MPa | 0.942 | 0.537 (GradientBoosting) | 0.528 (GradientBoosting_tuned) | -0.009 | -0.089 |
| Thermal_Conductivity_W_mK | 0.996 | 0.068 (RandomForest) | 0.269 (RandomForest_tuned) | +0.200 | -0.073 |

Note: 'best of N' is optimistically biased and the tuned side has more candidates; see the paired win probabilities in the PDF (Section 4).

## 90% interval coverage on held-out groups (nominal 0.90)

| Protocol | Model | Interval | Tensile | Yield | Hardness | Fatigue | Thermal cond. |
|---|---|---|---|---|---|---|---|
| random_6fold | RandomForest | RF tree 5-95 band | 0.79 | 0.80 | 0.81 | 0.80 | 0.80 |
| grade_6fold | RandomForest | grade-grouped conformal 90% | 0.87 | 0.87 | 0.93 | 0.90 | 0.93 |
| grade_6fold | RandomForest | RF tree 5-95 band | 0.44 | 0.47 | 0.50 | 0.46 | 0.42 |
| grade_6fold | ANN_MLP_scaledY_tuned | grade-grouped conformal 90% | 0.90 | 0.89 | 0.88 | 0.90 | 0.84 |
| grade_6fold | ExtraTrees_tuned | grade-grouped conformal 90% | 0.88 | 0.91 | 0.93 | 0.89 | 0.87 |
| grade_6fold | GradientBoosting_tuned | grade-grouped conformal 90% | 0.90 | 0.90 | 0.93 | 0.92 | 0.88 |
| grade_6fold | RandomForest_tuned | grade-grouped conformal 90% | 0.87 | 0.91 | 0.93 | 0.88 | 0.92 |
| grade_6fold | RandomForest_tuned | RF tree 5-95 band | 0.62 | 0.61 | 0.59 | 0.59 | 0.68 |
| category_LOCO_nocat | RandomForest | grade-grouped conformal 90% | 0.93 | 0.88 | 0.87 | 0.88 | 0.92 |
| category_LOCO_nocat | RandomForest | RF tree 5-95 band | 0.43 | 0.45 | 0.53 | 0.33 | 0.34 |
| category_LOCO_nocat | ANN_MLP_scaledY_tuned | grade-grouped conformal 90% | 0.86 | 0.83 | 0.87 | 0.86 | 0.94 |
| category_LOCO_nocat | ExtraTrees_tuned | grade-grouped conformal 90% | 0.85 | 0.89 | 0.87 | 0.88 | 0.88 |
| category_LOCO_nocat | GradientBoosting_tuned | grade-grouped conformal 90% | 0.87 | 0.94 | 0.87 | 0.83 | 0.92 |
| category_LOCO_nocat | RandomForest_tuned | grade-grouped conformal 90% | 0.74 | 0.89 | 0.87 | 0.84 | 0.96 |
| category_LOCO_nocat | RandomForest_tuned | RF tree 5-95 band | 0.41 | 0.43 | 0.65 | 0.45 | 0.54 |
