

# v2 Upgrade — Setup, Dashboard and Reproduction Instructions



All results are based on a **synthetic dataset** containing 1,000 records, 24 material grades, and 6 categories. They do not constitute external or real-world validation.



The v2 upgrade introduces grouped validation, nested model tuning, leave-category-out evaluation, grade-grouped conformal intervals, and improved input-range checks.



Improved model artifacts are stored in `models_v2/`. The original `models/` artifacts are preserved.



## Setup



Use the pinned scikit-learn version for compatibility with the saved model artifacts.



```bash

pip install -r requirements.txt

```



`scikit-learn==1.8.0` is pinned because the original GradientBoosting pickle may not load correctly with other versions, particularly 1.9.x.



Run commands from the project root (`project/`).



No additional packages are required beyond `requirements.txt` for normal dashboard usage.



`pdftotext`, provided by Poppler utilities, is needed only by `tests/test_v2_consistency.py`.



## Run the dashboard



From the project root, activate the configured virtual environment if applicable, then run:



```bash

python -m streamlit run app.py

```



The dashboard normally opens at:



```text

http://localhost:8501

```



## Dashboard usage



The current dashboard contains seven tabs. Improved model selection is automatic where the required v2 artifacts are available. Users do not need to switch manually between original and improved model configurations.



### 1. Dataset Explorer



Explore the material dataset, its records, categories, grades, and engineering-property distributions.



### 2. Property Prediction



- Select a material category and a real starting material grade.

- Adjust the available engineering input parameters.

- Review input-range checks.

- Predict tensile strength, yield strength, hardness, fatigue strength, and thermal conductivity.

- Review model-estimated 90% conformal intervals where available.

- Inspect grade-wise validation reliability information.



The configured model is selected automatically for each property. Predictions and uncertainty intervals are estimates, not guaranteed material properties.



### 3. Material Recommendation



Specify engineering requirements such as minimum tensile strength, minimum yield strength, maximum density, maximum cost, and minimum service temperature.



The application ranks candidate materials using a weighted multi-criteria matching score and displays their recorded dataset properties.



This recommendation workflow uses dataset values and is separate from machine-learning property prediction.



### 4. Model Performance



Review the model evaluation results, including:



- Historical random row-wise split and grade-leakage audit.

- Grade-wise six-fold validation.

- Leave-one-grade-out evaluation.

- R², MAE, and RMSE comparisons.

- Stored run variability and descriptive reliability classifications.

- Nested grouped cross-validation.

- Leave-category-out evaluation.

- Grade-grouped conformal interval coverage.

- Selected model configurations and validation summaries.

- Grouped-validation PDF report where available.



The historical random row-wise split is not evidence of generalization to unseen material grades.



### 5. Advanced AHP-TOPSIS



- Select an engineering application profile.

- Review AHP-derived criteria weights and consistency information.

- Rank eligible materials using TOPSIS.

- Compare leading recommendations.

- Explore optional risk-aware ranking and weight sensitivity analysis.



Risk-aware ranking uses an uncalibrated Random Forest tree-percentile estimate where available. Sensitivity analysis explores changes in rankings under perturbed criteria weights.



### 6. Uncertainty & SHAP



- Review model selection and grade-wise reliability by property.

- Inspect the original Random Forest tree-percentile prediction band.

- Review grade-grouped conformal intervals when the required artifacts are available.

- Explore Kernel-SHAP feature contributions for tensile-strength predictions.



The Random Forest tree-percentile band is uncalibrated and has no guaranteed coverage. Conformal intervals are model-estimated uncertainty ranges, not guarantees. SHAP feature attribution does not establish causation or physical mechanisms.



### 7. Feedback / Closed-Loop



- Accept or reject an AHP-TOPSIS recommendation.

- Optionally enter a feedback comment.

- Store feedback in `outputs/feedback_log.csv`.

- Review recorded feedback.

- Explore proposed criteria-weight adjustments.



The workflow is a prototype. Proposed weight adjustments are not automatically applied to the recommendation system or used to retrain models.



## Reproduce the v2 validation and artifacts



The following commands are optional reproduction procedures. They are not required to run the dashboard.



**Estimated runtime:** Approximately 55 minutes on 2 CPU cores for the first validation step, depending on the system.



```bash

PYTHONPATH=src python src/run_validation_v2.py

python src/build_models_v2.py

python src/make_v2_figures.py

python src/make_v2_report.py

python src/make_v2_docs.py

```



These procedures generate:



| Command | Main output |

|---|---|

| `run_validation_v2.py` | `outputs/v2_validation/` — summary JSON and out-of-fold predictions |

| `build_models_v2.py` | `models_v2/` — improved model artifacts |

| `make_v2_figures.py` | `outputs/v2_validation/figures/` |

| `make_v2_report.py` | `outputs/Material_Selection_Report_v2_GroupedValidation.pdf` |

| `make_v2_docs.py` | `VALIDATION_COMPARISON_V2.md` |



The validation script supports resuming work. After a completed run, the following command rebuilds the summary from cached folds:



```bash

python src/run_validation_v2.py --aggregate

```



The cache is stored in `outputs/v2_validation/_cache/`. It may not be included in a packaged project because of its size.



If the required v2 model artifacts are unavailable or fail to load in a different environment, consult the compatibility requirements and reproduction instructions before rebuilding them.



## Tests



The following test commands are documented for project verification. They are separate from normal dashboard startup.



```bash

python tests/test_v2_input_validity.py

python tests/test_v2_validation.py

python tests/test_v2_consistency.py

python tests/test_grouped_validation.py

python tests/test_phase2_integration.py

python tests/test_upgrade.py

python tests/smoke_streamlit_interactions.py

python tests/test_dataset_quality.py

```



The original delivery's test logs are stored in `test_results_v2/`.



## Important validation notes



- The original random row-wise split contains grade leakage because material grades appear in both training and testing.

- Grade-wise grouped validation is the relevant protocol for evaluating performance on unseen grades.

- Leave-category-out evaluation examines generalization to unseen material categories.

- Nested grouped cross-validation is used for model tuning and evaluation.

- Nominal 90% conformal intervals do not guarantee 90% coverage for every individual grade or category.

- All results remain based on synthetic data and should not be represented as external validation.



Refer to `VALIDATION_COMPARISON_V2.md` for the stored validation comparisons and numerical results.



## Never do



**Do not run `src/train_models.py --force-retrain` unless you explicitly intend to regenerate the original baseline artifacts.**



That command can overwrite historical model files in `models/` and outputs in `outputs/`.



The original baseline and improved v2 artifacts are maintained separately. Preserve that separation when reproducing or modifying the project.



