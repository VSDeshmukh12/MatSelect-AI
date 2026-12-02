# Automated Technical Verification Report

Generated: 2026-09-21T14:23:34
PASS: 13 | WARN: 1 | FAIL: 0

| Check | Status | Detail |
|---|---|---|
| Python syntax compilation | PASS | 17 files parsed |
| Required files | PASS | All required files are present |
| Duplicate Python basenames | PASS | 18 Python files checked |
| Package-mode imports | PASS | 16 modules imported |
| Dataset loading and schema | PASS | shape=(1000, 18); unique_names=24; categories=6 |
| Application profiles and weight sums | PASS | Six expected profiles; each sum is 1.0 |
| EMSI mapping | PASS | {"Fatigue_Strength_MPa": "RandomForest", "Hardness_HB": "GradientBoosting", "Tensile_Strength_MPa": "RandomForest", "Thermal_Conductivity_W_mK": "RandomForest", "Yield_Strength_MPa": "GradientBoosting"} |
| Model and preprocessing artifact loading | PASS | loaded=['RandomForest', 'GradientBoosting', 'ANN_MLP']; scaler=StandardScaler; encoders=dict |
| Prediction smoke tests | PASS | three models; 5 targets |
| TOPSIS recommendation smoke test | PASS | rows=8; profile=Automotive |
| Sensitivity configuration | PASS | Default perturbations are -0.20 and 0.20 |
| Uncertainty multiplier | PASS | multiplier=1.0; metrics_available=True |
| Kernel-SHAP analytical check | PASS | (np.float64(4.203584091921897e-09), 'exact') |
| Streamlit runtime | WARN | Streamlit executable not found; run manually |
