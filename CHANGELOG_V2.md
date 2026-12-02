---



## Dashboard presentation cleanup — 2026-12-01



The dashboard presentation was subsequently cleaned up in `app.py` to simplify the user experience while retaining the existing project workflows.



* Removed the manual original-versus-v2 model selection interface. Model selection is handled automatically where the required v2 artifacts are available.

* Updated the Property Prediction interface to use the configured model-selection workflow.

* Removed the dashboard Limitations expander as a presentation change. Project limitations remain documented in the README files and validation documentation.

* Simplified selected explanatory sections and reduced nonessential warning-style presentation.

* Updated Streamlit layout arguments to use `width="stretch"` instead of the deprecated `use_container_width` argument.

* Preserved the seven dashboard tabs and their existing workflows: Dataset Explorer, Property Prediction, Material Recommendation, Model Performance, Advanced AHP-TOPSIS, Uncertainty & SHAP, and Feedback / Closed-Loop.



**Verification scope:** The dashboard source was previously checked with Python compilation, and the seven tabs had previously been reported as working. This addendum does not claim that the full validation pipeline, model training, or test suite was rerun on this date.



