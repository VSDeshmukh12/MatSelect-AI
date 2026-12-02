# AI-Based Intelligent Material Selection and Mechanical Property Prediction System



A hybrid Machine Learning and Deep Learning decision-support system for mechanical engineering material selection. The project combines mechanical-property prediction, multi-criteria material recommendation, cost and sustainability considerations, model evaluation, and an interactive Streamlit dashboard.



> **Important — v2 validation and limitations**

>

> Read `README_V2.md`, `CHANGELOG_V2.md`, and `VALIDATION_COMPARISON_V2.md` before interpreting model results. Improved models and related artifacts are stored in `models_v2/`; the original `models/` artifacts are preserved. All dataset-based results are obtained using synthetic data and do not constitute external or real-world validation.



## Project structure



```text

project/

├── data/

│   └── materials_dataset.csv

├── src/

│   ├── preprocess.py

│   ├── train_models.py

│   ├── recommend.py

│   ├── make_plots.py

│   ├── generate_report.py

│   └── \[additional project modules]

├── models/                 # Original model artifacts

├── models_v2/              # Improved v2 model artifacts

├── outputs/                # Reports, metrics, plots and feedback

├── app.py                  # Seven-tab Streamlit dashboard

├── requirements.txt

├── README.md

├── README_V2.md

├── CHANGELOG_V2.md

└── VALIDATION_COMPARISON_V2.md

```



The project also includes supporting modules for AHP-TOPSIS recommendation, model selection, uncertainty estimation, SHAP explanations, risk-aware ranking, sensitivity analysis, and feedback processing. See `CODE_RECONSTRUCTION_STATUS.md` for reconstruction details.



## Setup



Use the project's compatible Python environment and install the dependencies:



```bash

pip install -r requirements.txt

```



**Compatibility note:** The saved model artifacts were created using scikit-learn 1.8.0. Use that version for the intended compatibility. Loading older serialized models with other scikit-learn versions may fail, particularly for GradientBoosting artifacts.



## Run the dashboard



From the project root, activate the configured virtual environment if applicable, then run:



```bash

python -m streamlit run app.py

```



The dashboard normally opens in your browser at:



```text

http://localhost:8501

```



The dashboard uses the improved model-selection workflow automatically where the required v2 artifacts are available. Users do not need to manually select between the original and improved model configurations.



## Dashboard features



The application contains seven tabs.



### 1. Dataset Explorer



\- Explore the material dataset and its available records.

\- Review material grades, categories, and engineering properties.

\- Inspect dataset distributions and descriptive information.



### 2. Property Prediction



\- Select a material category and starting material grade.

\- Adjust engineering input parameters, including density, melting point, maximum service temperature, cost, machinability, corrosion resistance, sustainability, and recyclability.

\- Predict tensile strength, yield strength, hardness, fatigue strength, and thermal conductivity.

\- Display model-estimated 90% conformal intervals where available.

\- Show grade-wise validation reliability information and input-range checks.



The application automatically selects the configured model for each property. Predictions are decision-support estimates, not guaranteed material properties.



### 3. Material Recommendation



\- Specify engineering requirements such as minimum tensile strength, minimum yield strength, maximum density, maximum cost, and minimum service temperature.

\- Rank candidate materials using a weighted multi-criteria matching score.

\- Compare recommended materials using their recorded dataset properties.



This recommendation engine uses material values from the dataset; it is separate from the machine-learning property prediction workflow.



### 4. Model Performance



\- Compare grade-wise six-fold and leave-one-grade-out validation results.

\- Review R², MAE, and RMSE metrics and their stored run variability.

\- Inspect model reliability classifications and weak or negative results.

\- Review the historical random row-wise split and its grade-leakage audit.

\- Examine improved validation results, including nested grouped cross-validation and leave-category-out evaluation.

\- Review conformal interval coverage and validation summaries.

\- Access the grouped-validation PDF report where available.



Reliability labels are descriptive indicators, not statistical guarantees. The model with the best relative score is not necessarily accurate enough for engineering use.



### 5. Advanced AHP-TOPSIS



\- Select an engineering application profile.

\- Review application-specific AHP criteria weights and consistency information.

\- Rank eligible materials using TOPSIS.

\- Inspect recommendation explanations and compare leading candidates.

\- Explore optional risk-aware ranking and weight sensitivity analysis.



Risk-aware ranking uses an uncalibrated Random Forest tree-percentile estimate where available. Sensitivity analysis explores how changes in criteria weights affect rankings; it does not establish real-world optimality.



### 6. Uncertainty & SHAP



\- Review model selection and grade-wise reliability by predicted property.

\- Inspect the original Random Forest tree-percentile prediction band.

\- Review grade-grouped conformal intervals when the required artifacts are available.

\- Explore Kernel-SHAP feature contributions for tensile-strength prediction.



The Random Forest tree-percentile band is uncalibrated and has no guaranteed coverage. Conformal intervals are model-estimated uncertainty ranges, not guarantees. SHAP describes feature contributions to a model prediction; it does not establish causation or a physical mechanism.



### 7. Feedback / Closed-Loop



\- Accept or reject an AHP-TOPSIS recommendation.

\- Optionally provide a feedback comment.

\- Store feedback in `outputs/feedback_log.csv`.

\- Review recorded feedback and explore proposed criteria-weight adjustments.



The feedback workflow is a prototype decision-support feature. Proposed weight adjustments are not automatically applied to the recommendation system or used to retrain models.



## Validation protocols — read before quoting performance



The project contains multiple validation protocols. They must not be interpreted as equivalent.



| Protocol | Purpose | Interpretation |

|---|---|---|

| Original random row-wise 80/20 split | Historical baseline | Grade leakage is present because test grades also occur in training |

| Grade-wise grouped validation | Evaluation on unseen material grades | Preferred protocol for claims about unseen grades |

| Leave-category-out evaluation | Evaluation on unseen material categories | Tests a more demanding extrapolation setting |

| Nested grouped cross-validation | Model tuning and evaluation within grouped validation | Reduces model-selection bias in the evaluation workflow |



The original random row-wise results are retained as historical artifacts and must not be presented as evidence of generalization to unseen material grades.



The grade-wise validation results are the relevant basis for unseen-grade performance claims. However, they are still based on synthetic data and are not external validation.



### Model performance limitations



The recorded grade-wise mean R² values for the original model comparisons are approximately 0.32–0.43. Thermal-conductivity prediction is particularly weak, with results around zero or below zero for some models.



A negative R² indicates that the model performs worse than a baseline that predicts the mean of the evaluated target values.



The earlier R² above 0.92 came from a random row-wise split with grade leakage. It should be treated only as a historical result, not as evidence of reliable prediction for unseen grades.



### EMSI model selection



EMSI selects a model for each property using the configured validation results. Selection of the highest-scoring model does not imply that its predictions are sufficiently accurate for engineering decisions.



The historical random-split selection is available separately through the `random_split_historical` protocol.



## Uncertainty estimation



Two uncertainty approaches are present in the project:



1\. **Random Forest tree-percentile band:** Uses the 5th–95th percentile of predictions across trees. It is uncalibrated and does not provide a nominal coverage guarantee. Previously measured grade-wise coverage was approximately 0.37–0.47 against a nominal 0.90.

2\. **Grade-grouped conformal intervals:** The improved v2 workflow provides nominal 90% conformal intervals based on grouped validation. Actual coverage can vary across grades and categories; nominal coverage is not a guarantee for every individual material.



Refer to `outputs/grouped_validation/uncertainty_coverage.json` and `VALIDATION_COMPARISON_V2.md` for the stored validation results.



## Reproduction and maintenance



The following commands are optional reproduction procedures, not part of normal dashboard startup.



**Caution:** Do not run the original training pipeline unless you deliberately intend to regenerate and potentially overwrite historical baseline artifacts.



```bash

python src/train_models.py

python src/make_plots.py

python src/generate_report.py

```



In particular, `src/train_models.py` can overwrite files under `models/` and historical output metrics. Preserve the original artifacts unless a controlled retraining exercise is explicitly intended.



The v2 validation and model-building scripts are separate reproduction workflows. Consult `README_V2.md` and `CHANGELOG_V2.md` before running them.



Existing tests and verification scripts are documented in the project. They are not required to launch the dashboard.



## Implemented objectives and scope



| Objective | Implementation |

|---|---|

| Mechanical-property prediction | Regression models for tensile strength, yield strength, hardness, fatigue strength, and thermal conductivity |

| Material recommendation | Weighted multi-criteria recommendation and advanced AHP-TOPSIS ranking |

| Hybrid ML and DL | Random Forest, Gradient Boosting, and MLP neural-network models |

| Model evaluation | Random row-wise historical baseline, grade-wise validation, leave-category-out evaluation, and nested grouped validation |

| Uncertainty and explainability | Conformal intervals, Random Forest tree-percentile estimates, and SHAP feature attribution |

| Interactive dashboard | Seven-tab Streamlit application |

| Feedback workflow | Recommendation feedback logging and proposed weight adjustments |

| PDF reporting | Engineering and grouped-validation reports through the available report-generation workflows |



Sustainability scoring uses a dataset field in material ranking. Dedicated industrial failure prediction, live sensor integration, and real-time predictive maintenance are not implemented in this project.



CAD/CAE integration, cloud deployment, and Industry 4.0 connectivity remain future-scope possibilities.



## Dataset notes and limitations



`data/materials_dataset.csv` contains 1,000 records representing 24 material grades across six material categories.



It is a reference-informed synthetic dataset generated within intended engineering property ranges. It is not a collection of laboratory measurements, a verified industrial database, or an externally validated materials reference.



The dataset is useful for developing and demonstrating the AI pipeline. It should not be treated as a substitute for certified material datasheets, laboratory testing, or engineering standards.



When using this project in academic reports, presentations, or a thesis, clearly identify the dataset as synthetic and distinguish model estimates from measured engineering properties.



## Important engineering disclaimer



This project is an academic decision-support prototype. Its predictions and recommendations should not be used as the sole basis for material selection, component design, safety-critical calculations, or industrial approval.



Always verify material properties using authoritative datasheets, applicable standards, and qualified engineering assessment.



