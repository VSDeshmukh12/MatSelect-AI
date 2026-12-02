# Unresolved limitations (v2)



1. **Synthetic data.** No result is external or real-world validation. Documented dataset anomalies (K2-K5: yield for brittle ceramics, mixed hardness scales, fatigue > yield in 49 rows, melting-point semantics) are unrepaired by design.



2. **Only 24 grades / 6 categories.** Grade-bootstrap 95% CIs are wide (e.g. grade-wise tensile R2 CIs span 0.3-0.5 units); most between-model differences are not statistically distinguishable.



3. **Tuning gains are small and mixed.** Paired win probabilities: RF_tuned beats RF clearly only for thermal conductivity (P=0.95); GB_tuned vs GB, ExtraTrees_tuned vs ExtraTrees show no gain (ET tuned is slightly worse); the MLP variant mixes tuning with target standardisation. Ridge (a linear model) is competitive with trees on tensile/yield/fatigue.



4. **Leave-category-out is poor.** Most tree/MLP R2 values are below or near the training-mean baseline, many negative; the models do not extrapolate to new material classes. Only Ridge keeps positive R2 for tensile/yield/fatigue.



5. **Thermal conductivity** stays the weakest target (best grade-wise R2 about 0.27, CI includes 0 for most models); do not use it for decisions.



6. **Conformal intervals** are marginal and constant-width. Average coverage on held-out grades is \~0.87-0.94, but the worst single grades have coverage near 0, and category-held-out coverage for RF_tuned tensile is 0.74. They exclude measurement scatter and do not apply to new categories.



7. **Final v2 models** are fit on all rows and have no held-out score of their own; nested CV is the estimate. Pickles are scikit-learn-version specific (rebuild with `src/build_models_v2.py`).



8. **Corrosion/recyclability constant per grade** nearly identify grades together with category, so models partly look grades up.



9. **Selection score** (mean of per-target R2 clipped at -1) and the small grids are design choices; other criteria might choose differently. "Best of N" headline numbers are optimistically biased and the tuned side has more candidates.



10. **Seeds:** tuned models use 2 outer repeats (original-config models 5); LOGO and leave-category-out are single deterministic runs.



11. **Not changed:** the original `models/`, Figures 1-8, Phase-2 and Day-8 PDFs still reflect the random split; they are retained as historical documents. The dashboard uses automatic model selection where the required v2 artifacts are available. The original Random Forest tree-percentile uncertainty band remains available in Uncertainty & SHAP; it is uncalibrated and does not provide guaranteed coverage.



12. **Original GB pickle** still needs scikit-learn 1.8.0.

