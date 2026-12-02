# Automated Technical Verification Report

Generated: 2026-10-13T04:41:35
PASS: 16 | WARN: 1 | FAIL: 1

| Check | Status | Detail |
|---|---|---|
| Python syntax compilation | PASS | 25 files parsed |
| Required files | PASS | All required files are present |
| Duplicate Python basenames | PASS | 26 Python files checked |
| Package-mode imports | PASS | 18 modules imported |
| Dataset loading and schema | PASS | shape=(1000, 18); unique_names=24; categories=6 |
| Application profiles and weight sums | PASS | Six expected profiles; each sum is 1.0 |
| EMSI historical mapping (original random split) | PASS | reproduces original selection: {"Fatigue_Strength_MPa": "RandomForest", "Hardness_HB": "GradientBoosting", "Tensile_Strength_MPa": "RandomForest", "Thermal_Conductivity_W_mK": "RandomForest", "Yield_Strength_MPa": "GradientBoosting"} |
| EMSI default mapping (grade-wise, used for unseen-grade selection) | PASS | {"Fatigue_Strength_MPa": "GradientBoosting", "Hardness_HB": "GradientBoosting", "Tensile_Strength_MPa": "GradientBoosting", "Thermal_Conductivity_W_mK": "RandomForest", "Yield_Strength_MPa": "GradientBoosting"}; default_is_grouped=True; differs_from_historical={'Tensile_Strength_MPa': ('RandomForest', 'GradientBoosting'), 'Fatigue_Strength_MPa': ('RandomForest', 'GradientBoosting')} |
| Original metrics preserved | PASS | outputs/model_metrics.json SHA-256 matches recorded value |
| Negative grade-wise R2 values retained (not hidden) | PASS | [('ANN_MLP', 'Thermal_Conductivity_W_mK', -0.133)] |
| Model and preprocessing artifact loading | FAIL | ModuleNotFoundError("No module named '_loss'") |
| Prediction smoke tests | WARN | Could not reproduce automatically; check project-root execution context: No module named '_loss' |
| TOPSIS recommendation smoke test | PASS | rows=8; profile=Automotive |
| Sensitivity configuration | PASS | Default perturbations are -0.20 and 0.20 |
| Uncertainty calibration status | PASS | multiplier=1.0; calibration_applied=False (raw, uncalibrated tree band) |
| Kernel-SHAP analytical check | PASS | (np.float64(4.203584091921897e-09), 'exact') |
| Streamlit AppTest (all tabs, Model Performance toggled) | PASS | tabs=7; no exceptions; warnings=2 |
| Streamlit server health | PASS | HTTP 200; body=ok |
