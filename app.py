"""
AI-Based Intelligent Material Selection and Mechanical Property
Prediction System - Interactive Dashboard.

Run locally with:
    pip install -r requirements.txt
    streamlit run app.py

This ties together the preprocessing, hybrid ML/DL models, and the
multi-criteria recommendation engine into a single interactive UI, per
Objective #6 of the project (user-friendly dashboard for visualization
and engineering analysis) and Objective #7 (PDF report generation).
"""
import sys
import os
import math
from pathlib import Path

# UPGRADE: every path below is anchored to this file, so the app works from any launch directory.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from recommend import recommend_materials, load_materials
import metrics_protocols as mp
import model_selection as msel
import input_validity as iv
import metrics_v2 as m2
import v2_predict as v2p
import prediction_reliability as rel

st.set_page_config(page_title="AI Material Selection System", layout="wide")

DATA_PATH = str(ROOT / "data" / "materials_dataset.csv")
MODELS_DIR = str(ROOT / "models")


@st.cache_data
def get_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def get_models():
    # PHASE 2: a model that fails to unpickle (e.g. scikit-learn version mismatch) no longer crashes the
    # whole dashboard; the failure is collected and shown as a warning instead.
    models, errors = {}, {}
    for name in ["RandomForest", "GradientBoosting", "ANN_MLP"]:
        path = f"{MODELS_DIR}/{name}.joblib"
        if os.path.exists(path):
            try:
                models[name] = joblib.load(path)
            except Exception as exc:  # noqa: BLE001
                errors[name] = f"{type(exc).__name__}: {exc}"
    # UPGRADE: a missing or unloadable scaler/encoders file is reported instead of crashing the tabs.
    prep = {}
    for name in ["scaler", "encoders"]:
        path = f"{MODELS_DIR}/{name}.joblib"
        prep[name] = None
        if not os.path.exists(path):
            errors[name] = f"file not found: {path}"
            continue
        try:
            prep[name] = joblib.load(path)
        except Exception as exc:  # noqa: BLE001
            errors[name] = f"{type(exc).__name__}: {exc}"
    return models, prep["scaler"], prep["encoders"], errors


@st.cache_resource
def get_v2_bundles():
    # V2: improved models live in models_v2/ (never in models/). A missing/unloadable bundle is reported, not fatal.
    return v2p.load_bundles()


df = get_data()
models, scaler, encoders, model_load_errors = get_models()
v2_bundles, v2_errors = get_v2_bundles()

st.title("AI-Based Intelligent Material Selection & Property Prediction System")
st.caption("Hybrid Machine Learning + Deep Learning decision-support platform for "
           "mechanical engineering material selection.")
# Research provenance is documented in the project report.
for _name, _err in model_load_errors.items():
    st.caption(f"'{_name}' could not be loaded and is unavailable: {_err}. "
               + ("" if _err.startswith("file not found") else
                  "(Saved models were pickled with scikit-learn 1.8.0; install that version to load them.)"))

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "Dataset Explorer", "Property Prediction", "Material Recommendation", "Model Performance",
    "Advanced AHP-TOPSIS", "Uncertainty & SHAP", "Feedback / Closed-Loop",
])

# ---------------- Tab 1: Dataset Explorer ----------------
with tab1:
    st.subheader("Material Dataset")
    cat_filter = st.multiselect("Filter by category", sorted(df["Material_Category"].unique()))
    view = df[df["Material_Category"].isin(cat_filter)] if cat_filter else df
    st.dataframe(view, width='stretch', height=350)

    c1, c2 = st.columns(2)
    with c1:
        fig1 = px.scatter(view, x="Density_g_cm3", y="Tensile_Strength_MPa",
                           color="Material_Category", hover_name="Material_Name",
                           title="Tensile Strength vs Density")
        st.plotly_chart(fig1, width='stretch')
    with c2:
        fig2 = px.box(view, x="Material_Category", y="Cost_USD_per_kg",
                       title="Cost Distribution by Category")
        fig2.update_xaxes(tickangle=30)
        st.plotly_chart(fig2, width='stretch')

# ---------------- Tab 2: Property Prediction ----------------
# V2: (a) the old category-wide min/max warning (which fired for every default Alloy input and ignored
# corrosion/recyclability) is replaced by src/input_validity.py: sliders start from a REAL grade, and every
# warning states what is out of range and why; (b) an optional improved model set (models_v2/, tuned with
# nested grouped CV) adds a grade-grouped conformal 90% interval. The original models and their behaviour are kept.
with tab2:
    st.subheader("Predict Mechanical Properties from Material Attributes")
    if not v2_bundles or not m2.available():
        st.error("Prediction models are unavailable. Please check the improved model files.")
    else:
        # Slider limits come from the dataset's observed ranges (inward-rounded) so inputs stay inside the range
        # the models were trained on; the STARTING VALUES come from a real grade (see input_validity.grade_defaults).
        def _lo(col, step=1.0):
            return round(math.ceil(round(float(df[col].min()) / step, 6)) * step, 6)

        def _hi(col, step=1.0):
            return round(math.floor(round(float(df[col].max()) / step, 6)) * step, 6)

        # Improved models and per-property defaults are selected automatically.
        use_v2 = True
        _sel2 = m2.emsi_selection()

        _SK = {"Density_g_cm3": "dens", "Melting_Point_C": "melt", "Max_Service_Temp_C": "tmax", "Cost_USD_per_kg": "cost",
               "Machinability_Index_1to10": "mach", "Sustainability_Score_0to100": "sust"}

        def _apply_grade(g):
            for _f, _kk in _SK.items():
                st.session_state[_kk] = iv.grade_defaults(df, g)[_f]
            st.session_state["corr"], st.session_state["recy"] = iv.grade_categorical(df, g)

        if "dens" not in st.session_state:     # first load: start from a real grade of the first category
            _c0 = sorted(df["Material_Category"].unique())[0]
            _apply_grade(iv.grades_in_category(df, _c0)[0])

        col0, col0b, col0c = st.columns([2, 3, 2])
        with col0:
            category = st.selectbox("Material Category", sorted(df["Material_Category"].unique()))
        _grades = iv.grades_in_category(df, category)
        with col0b:
            ref_grade = st.selectbox("Select a material", _grades,
                                     key=f"refgrade_{category}")
        with col0c:
            st.write("")
            st.button("Load this grade's values", key="load_grade", on_click=_apply_grade, args=(ref_grade,))

        col1, col2, col3 = st.columns(3)
        with col1:
            density = st.slider("Density (g/cm3)", _lo("Density_g_cm3", 0.01), _hi("Density_g_cm3", 0.01),
                                step=0.01, key="dens")
            melting = st.slider("Melting Point (C)", int(_lo("Melting_Point_C")), int(_hi("Melting_Point_C")), key="melt")
        with col2:
            max_temp = st.slider("Max Service Temperature (C)", int(_lo("Max_Service_Temp_C")),
                                 int(_hi("Max_Service_Temp_C")), key="tmax")
            cost = st.slider("Cost (USD/kg)", _lo("Cost_USD_per_kg", 0.1), _hi("Cost_USD_per_kg", 0.1), step=0.1, key="cost")
        with col3:
            machinability = st.slider("Machinability Index (1-10)", _lo("Machinability_Index_1to10", 0.1),
                                      _hi("Machinability_Index_1to10", 0.1), step=0.1, key="mach")
            sustainability = st.slider("Sustainability Score (0-100)", int(_lo("Sustainability_Score_0to100")),
                                       int(_hi("Sustainability_Score_0to100")), key="sust")
        colc1, colc2 = st.columns(2)
        _co = ["Low", "Medium", "High"]
        _re = ["Yes", "No", "Partial"]
        with colc1:
            corrosion = st.selectbox("Corrosion Resistance", _co, key="corr")
        with colc2:
            recyclable = st.selectbox("Recyclability", _re, key="recy")
        _values = {"Density_g_cm3": density, "Melting_Point_C": melting, "Max_Service_Temp_C": max_temp,
                   "Cost_USD_per_kg": cost, "Machinability_Index_1to10": machinability,
                   "Sustainability_Score_0to100": sustainability}
        _chk = iv.check_input(df, category, _values, corrosion, recyclable)

        if not _chk.ok:
            for _m in _chk.messages():
                st.warning(_m)
        def _show_prediction_results(_res):
            _main, _exp = rel.split_main_and_experimental(_res)
            _main = _main.drop(columns=["Model", "Note"], errors="ignore")
            st.table(_main)

        model_choice = rel.DEFAULT_MODEL_LABEL

        if st.button("Predict Properties"):
            target_cols = ["Tensile_Strength_MPa", "Yield_Strength_MPa", "Hardness_HB",
                           "Fatigue_Strength_MPa", "Thermal_Conductivity_W_mK"]
            if not use_v2:
                row = pd.DataFrame([{
                    "Material_Category": encoders["Material_Category"].transform([category])[0],
                    "Density_g_cm3": density,
                    "Melting_Point_C": melting,
                    "Max_Service_Temp_C": max_temp,
                    "Cost_USD_per_kg": cost,
                    "Corrosion_Resistance": encoders["Corrosion_Resistance"].transform([corrosion])[0],
                    "Machinability_Index_1to10": machinability,
                    "Sustainability_Score_0to100": sustainability,
                    "Recyclability": encoders["Recyclability"].transform([recyclable])[0],
                }])
                row_scaled = scaler.transform(row)
                pred = models[model_choice].predict(row_scaled)[0]
                # Grade-wise reference numbers now come from the v2 re-run (same default models/hyper-parameters,
                # pinned scikit-learn) so that dashboard, figures and PDF quote ONE metric file.
                result = pd.DataFrame({"Property": target_cols, "Predicted Value": np.round(pred, 1)})
                _neg = [t for t, v in zip(target_cols, pred) if v < 0]
                result["Plausibility"] = ["NEGATIVE - physically implausible" if v < 0 else "ok" for v in pred]
                if m2.available():
                    _g6 = m2.load_summary()["protocols"]["grade_6fold"]["results"]
                    if model_choice in _g6:
                        result["Grade-wise R2 (unseen grades)"] = [
                            round(_g6[model_choice]["summary"][t]["R2"]["mean"], 3) for t in target_cols]
                        result["Reliability"] = [m2.reliability(_g6[model_choice]["summary"][t]["R2"]["mean"],
                                                                _g6[model_choice]["ci_R2_seed0"][t]) for t in target_cols]
                else:
                    _g = mp.load_grouped(mp.PROTOCOL_GROUPED) if mp.GROUPED_METRICS_PATH.exists() else None
                    if _g and model_choice in _g:
                        result["Grade-wise R2 (unseen grades)"] = [round(_g[model_choice][t]["R2"], 3) for t in target_cols]
                        result["Reliability"] = [mp.reliability_label(_g[model_choice][t]["R2"]) for t in target_cols]
                _show_prediction_results(result)
            else:
                _rowv2 = pd.DataFrame([{"Material_Category": category, **_values, "Corrosion_Resistance": corrosion,
                                        "Recyclability": recyclable}])
                _g6 = m2.load_summary()["protocols"]["grade_6fold"]["results"]
                _fam_for = {t: (_sel2["properties"][t]["selected_family"] if model_choice == rel.DEFAULT_MODEL_LABEL else model_choice)
                            for t in target_cols}
                _p = {}
                for fam in set(_fam_for.values()):
                    _p[fam] = v2p.predict(v2_bundles[fam], _rowv2)
                pred = np.array([_p[_fam_for[t]][0][0, i] for i, t in enumerate(target_cols)])
                lo = np.array([_p[_fam_for[t]][1][0, i] for i, t in enumerate(target_cols)])
                hi = np.array([_p[_fam_for[t]][2][0, i] for i, t in enumerate(target_cols)])
                _neg = [t for t, v in zip(target_cols, pred) if v < 0]
                _cov = {}
                for fam in set(_fam_for.values()):
                    _c = _g6[fam].get("conformal_90")
                    _cov[fam] = _c["coverage_mean"] if _c else [float("nan")] * 5
                result = pd.DataFrame({
                    "Property": target_cols, "Model": [rel.display_model_name(_fam_for[t]) for t in target_cols],
                    "Predicted Value": np.round(pred, 1),
                    "90% interval (conformal)": [f"{l:.1f} to {h:.1f}" for l, h in zip(lo, hi)],
                    "Plausibility": ["NEGATIVE - physically implausible" if v < 0 else
                                     ("ok (lower bound < 0)" if l < 0 else "ok") for v, l in zip(pred, lo)],
                    "Nested grade-wise R2": [round(_g6[_fam_for[t]]["summary"][t]["R2"]["mean"], 3) for t in target_cols],
                    "R2 95% CI (grade bootstrap)": [f"{_g6[_fam_for[t]]['ci_R2_seed0'][t][0]:.2f} to "
                                                    f"{_g6[_fam_for[t]]['ci_R2_seed0'][t][1]:.2f}" for t in target_cols],
                    "Reliability": [m2.reliability(_g6[_fam_for[t]]["summary"][t]["R2"]["mean"],
                                                   _g6[_fam_for[t]]["ci_R2_seed0"][t]) for t in target_cols],
                    "Measured coverage on unseen grades": [round(_cov[_fam_for[t]][i], 2) for i, t in enumerate(target_cols)],
                })
                _show_prediction_results(result)
                st.caption("The 90% conformal intervals are model-estimated uncertainty ranges, not guarantees.")
            if _neg:
                st.warning("Physically implausible output: the selected model predicted a NEGATIVE value for "
                           + ", ".join(t.replace("_", " ") for t in _neg)
                           + ". The raw model output is shown unmodified (not clamped or corrected). Strength, hardness "
                           "and conductivity cannot be negative; treat this as a model failure for these inputs, not a result.")

# ---------------- Tab 3: Material Recommendation ----------------
with tab3:
    st.subheader("Intelligent Material Recommendation")
    st.caption("Set engineering constraints; the engine ranks materials with a "
               "weighted multi-criteria match score (one best-scoring row per material grade).")
    c1, c2, c3 = st.columns(3)
    with c1:
        min_tensile = st.number_input("Min Tensile Strength (MPa)", 0, 2000, 300)
        min_yield = st.number_input("Min Yield Strength (MPa)", 0, 2000, 200)
    with c2:
        max_density = st.number_input("Max Density (g/cm3)", 0.0, 10.0, 5.0)
        max_cost = st.number_input("Max Cost (USD/kg)", 0.0, 100.0, 15.0)
    with c3:
        min_temp = st.number_input("Min Service Temp Capability (C)", 0, 2500, 0)
        top_n = st.slider("Number of results", 3, 20, 10)

    if st.button("Get Recommendations"):
        ranked, err = recommend_materials(
            min_tensile=min_tensile, min_yield=min_yield,
            min_temp_capability=min_temp, max_cost=max_cost,
            max_density=max_density, top_n=top_n, df=df,
        )
        if err:
            st.error(err)
        else:
            st.dataframe(
                ranked,
                width='stretch',
                hide_index=True,
                height="content",
                column_config={
                    "Material_ID": st.column_config.TextColumn("Material ID", width="small"),
                    "Material_Name": st.column_config.TextColumn("Material Name", width="large"),
                    "Material_Category": st.column_config.TextColumn("Category", width="medium"),
                    "Match_Score": st.column_config.NumberColumn("Match Score", format="%.2f"),
                    "Tensile_Strength_MPa": st.column_config.NumberColumn("Tensile (MPa)", format="%.1f"),
                    "Yield_Strength_MPa": st.column_config.NumberColumn("Yield (MPa)", format="%.1f"),
                    "Density_g_cm3": st.column_config.NumberColumn("Density (g/cm³)", format="%.2f"),
                    "Cost_USD_per_kg": st.column_config.NumberColumn("Cost (USD/kg)", format="%.2f"),
                    "Sustainability_Score_0to100": st.column_config.NumberColumn("Sustainability", format="%.1f"),
                    "Recommended_Application": st.column_config.TextColumn("Recommended Application", width="large"),
                },
            )
            fig = px.bar(
                ranked,
                x="Material_Name",
                y="Match_Score",
                color="Material_Category",
                title="Recommendation Match Scores",
                category_orders={"Material_Name": ranked["Material_Name"].tolist()}
            )
            fig.update_xaxes(tickangle=30)
            st.plotly_chart(fig, width='stretch')

# ---------------- Tab 4: Model Performance ----------------
# PHASE 2: shows BOTH validation protocols side by side. The original random-split metrics
# (outputs/model_metrics.json) are read-only historical data; grade-wise metrics come from
# outputs/grouped_validation/.
with tab4:
    st.subheader("Model Performance")
    with st.expander("What do the validation protocols mean?", expanded=False):
        st.markdown(rel.PROTOCOL_EXPLANATION)
    if not (mp.ORIGINAL_METRICS_PATH.exists() and mp.GROUPED_METRICS_PATH.exists()):
        st.error("Metric files missing. Original: outputs/model_metrics.json; grade-wise: "
                 "outputs/grouped_validation/grouped_validation_metrics.json (run `python src/validate_grouped.py`).")
    else:
        cmp = mp.comparison_table()
        metric = st.radio("Metric", ["R2", "MAE", "RMSE"], horizontal=True, key="perf_metric")
        short = {"grade-wise 6-fold": "Grade-wise 6-fold (unseen grades)",
                 "grade-wise LOGO": "Grade-wise leave-one-grade-out"}
        # Run counts / range / SD come from the stored per-run values of the SAME model under the SAME protocol in
        # the SAME file the displayed means come from (grouped_validation_metrics.json). Nothing is pooled across
        # protocols and nothing is recomputed: a single stored run has no range and no SD (None -> no error bar).
        _gres = json.load(open(mp.GROUPED_METRICS_PATH))["results"]
        _runs = {("grade-wise 6-fold", m): rel.stored_runs(_gres[mp.PROTOCOL_GROUPED][m]) for m in mp.MODELS}
        _runs.update({("grade-wise LOGO", m): rel.stored_runs(_gres[mp.PROTOCOL_LOGO][m]) for m in mp.MODELS})
        long_rows = []
        for _, r in cmp.iterrows():
            for key, lab in short.items():
                _sd = rel.run_sd(_runs[(key, r["Model"])], r["Property"]) if metric == "R2" else None
                long_rows.append({"Model": rel.display_model_name(r["Model"]), "Property": r["Property"], "Protocol": lab,
                                  metric: r[f"{metric} ({key})"],
                                  "SD across stored runs": float("nan") if _sd is None else _sd})
        ldf = pd.DataFrame(long_rows)
        fig = px.bar(ldf, x="Protocol", y=metric, color="Model", barmode="group", facet_col="Property",
                     error_y="SD across stored runs" if metric == "R2" else None,
                     title=f"{metric} by protocol, model and property"
                           + (" (R2 error bars: SD across each protocol's stored runs; none for single-run protocols)"
                              if metric == "R2" else ""))
        fig.update_yaxes(matches=None)
        fig.update_xaxes(showticklabels=False, title=None)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1].replace("_", " ")))
        if metric == "R2":
            fig.add_hline(y=0, line_dash="dot", line_color="#555555", annotation_text="R2 = 0 (predicts the mean)",
                          annotation_position="bottom right")
        st.plotly_chart(fig, width='stretch')
        st.caption("Bars are in protocol order left-to-right: grade-wise 6-fold, grade-wise LOGO. "
                   "Y-axes are not truncated; negative R2 is shown as is.")

        show = cmp[["Model", "Property", f"{metric} (grade-wise 6-fold)", f"{metric} (grade-wise LOGO)"]].copy()
        show["Grade-wise 6-fold runs"] = [rel.n_runs(_runs[("grade-wise 6-fold", _m)]) for _m in cmp["Model"]]
        show["Grade-wise LOGO runs"] = [rel.n_runs(_runs[("grade-wise LOGO", _m)]) for _m in cmp["Model"]]
        if metric == "R2":
            for _k, _lab in (("grade-wise 6-fold", "Grade-wise 6-fold"), ("grade-wise LOGO", "Grade-wise LOGO")):
                show[f"{_lab} R2 SD across runs"] = [rel.run_sd_text(_runs[(_k, _m)], _t)
                                                     for _m, _t in zip(cmp["Model"], cmp["Property"])]
                show[f"{_lab} R2 range across runs (min to max)"] = [rel.run_range_text(_runs[(_k, _m)], _t)
                                                                     for _m, _t in zip(cmp["Model"], cmp["Property"])]
            show["Training-mean baseline R2"] = cmp["R2 of training-mean baseline (grade-wise 6-fold)"]
            show["Reliability (grade-wise)"] = cmp["Reliability (grade-wise 6-fold R2)"]
        show["Note"] = [rel.property_note(_t) for _t in cmp["Property"]]
        show["Model"] = [rel.display_model_name(_m) for _m in show["Model"]]
        st.dataframe(show.round(3), width='stretch', hide_index=True)
        st.caption("Reliability labels are descriptive conventions on grade-wise 6-fold R2 (" + mp.WEAK_R2_TIERS +
                   "); they are not statistical tests.")

        weak = mp.weak_results(mp.PROTOCOL_GROUPED, 0.25)
        if weak:
            st.caption("Weak / negative results under grade-wise validation (R2 < 0.25): " +
                     "\n".join(f"- **{t.replace('_', ' ')}** - {rel.display_model_name(m)}: R2 = {r2:.5f} ({lab})" for m, t, r2, lab in weak) +
                     "\n\n**Thermal conductivity is the weakest target**; the MLP is worse than predicting the training mean. "
                     "Do not rely on these predictions.")

        st.markdown("#### " + rel.SELECTION_HEADING)
        st.caption(rel.SELECTION_CAPTION + " Reproduce with `python src/model_selection.py`.")
        sel = msel.selection_report("grouped")
        sel_l = msel.selection_report("grouped_logo")
        sel_rows = []
        for t in mp.TARGETS:
            e = sel["properties"][t]
            flags = [e["reliability_label"]] + (["TIE within 1 SD"] if e.get("tie_within_1SD") else [])
            sel_rows.append({"Property": t, rel.DEFAULT_COLUMN_6FOLD: rel.display_model_name(e["selected_model"]),
                             "Winner R2": round(e["winner_R2"], 3), "Flags": ", ".join(flags),
                             rel.DEFAULT_COLUMN_LOGO: rel.display_model_name(sel_l["properties"][t]["selected_model"]),
                             "Note": rel.property_note(t)})
        st.dataframe(pd.DataFrame(sel_rows), width='stretch', hide_index=True)
        st.caption(f"Highest mean R2 across properties (grade-wise 6-fold): {rel.display_model_name(sel['best_single_model_by_mean_R2'])}. The "
                   "default picks the least-bad model, not a good one; selections differ between protocols and properties, "
                   "which is further evidence that no model is established as best.")

        with st.expander(rel.ROWWISE_EXPANDER_LABEL, expanded=False):
            st.caption(rel.ROWWISE_NOTE)
            st.dataframe(cmp[["Model", "Property", f"{metric} (original random split)"]]
                         .rename(columns={f"{metric} (original random split)": f"{metric} (row-wise random split, grade leakage)"})
                         .assign(Model=lambda d: d["Model"].map(rel.display_model_name))
                         .round(3), width='stretch', hide_index=True)

        with st.expander("Leakage audit of the original random split"):
            _a = str(ROOT / "outputs" / "grouped_validation" / "original_split_audit.json")
            _i = str(ROOT / "outputs" / "grouped_validation" / "grade_identifiability.json")
            if os.path.exists(_a):
                a = json.load(open(_a))
                st.write(f"- {a['grades_in_both_train_and_test']} of {a['n_grades']} grades appear in both train and test.")
                st.write(f"- {a['test_rows_whose_grade_is_in_train']} of {a['n_test']} test rows "
                         f"({a['test_rows_whose_grade_is_in_train_pct']:.0f}%) have a grade that is also in training.")
                st.write("- Label encoders were fit on the full dataset before the split; scaler and models on training rows only.")
                st.write(f"- Saved models reproduce the reported metrics (max abs diff {a['saved_models_recompute_vs_reported_max_abs_diff']}).")
            if os.path.exists(_i):
                i = json.load(open(_i))
                st.write(f"- Grade identifiable from the 9 input features with "
                         f"{i['grade_identification_accuracy_from_9_features_on_original_test_rows']*100:.0f}% accuracy "
                         f"(chance {i['chance_level']*100:.1f}%).")

        _c = str(ROOT / "outputs" / "grouped_validation" / "uncertainty_coverage.json")
        if os.path.exists(_c):
            with st.expander("Prediction-interval coverage (Random Forest tree band, nominal 90%)"):
                cov = json.load(open(_c))
                st.dataframe(pd.DataFrame([{"Property": t,
                                            rel.ROWWISE_COVERAGE_COLUMN: round(cov["random_6fold"][t]["coverage_mean"], 3),
                                            "Grade-wise 6-fold coverage": round(cov["grouped_6fold"][t]["coverage_mean"], 3),
                                            "Nominal": cov["nominal_coverage"]} for t in mp.TARGETS]),
                             width='stretch', hide_index=True)
                st.caption("The band is uncalibrated and over-confident (no calibration is applied; no coverage guarantee).")

        with st.expander("Improved-model validation: grouped CV, nested tuning, leave-category-out and conformal intervals", expanded=False):
            # ------------------------------------------------------------------ V2 validation section
            st.markdown("---")
            st.markdown("### Improved-model validation: grouped CV, nested tuning, leave-category-out, conformal intervals")
            if not m2.available():
                st.caption("Improved-model validation outputs are not available.")
            else:
                _s2 = m2.load_summary()
                st.caption(f"All numbers below are read from the stored validation summary "
                           f"(SHA-256 {m2.summary_sha256()[:16]}...; scikit-learn {_s2['env']['sklearn']}). " + rel.GENERATED_DATA_SENTENCE +
                           " None of this is external or real-world validation. Tuned results are NESTED: hyper-parameters "
                           "were chosen inside each outer training set without seeing the held-out grades/categories.")
                _mt = m2.metrics_table(_s2)
                st.markdown("**Headline: does tuning help? (grade-wise 6-fold, mean over each model's stored runs)**")
                _hc = m2.headline_comparison(_s2)
                _g6s = _s2["protocols"]["grade_6fold"]["results"]
                _hc = _hc.assign(
                    runs_original=[len(_g6s[m]["seeds"]) for m in _hc["best_original_model"]],
                    runs_tuned=[len(_g6s[m]["seeds"]) for m in _hc["best_tuned_model"]],
                    best_original_model=_hc["best_original_model"].map(rel.display_model_name),
                    best_tuned_model=_hc["best_tuned_model"].map(rel.display_model_name))
                st.dataframe(_hc.drop(columns=["historical_random_split_R2_best"]).rename(columns={
                    "target": "Property", "historical_random_split_R2_best": "Historical random-split R2 (best, leaky)",
                    "gradewise_R2_best_original_model": "Grade-wise R2, best ORIGINAL model",
                    "best_original_model": "Original model", "runs_original": "Runs (original model)",
                    "gradewise_R2_best_tuned_model": "Grade-wise R2, best TUNED model", "best_tuned_model": "Tuned model",
                    "runs_tuned": "Runs (tuned model)",
                    "delta_tuned_minus_original": "Change (tuned - original)",
                    "mean_baseline_R2": "Training-mean baseline R2"}).round(3), width='stretch', hide_index=True)
                st.caption("A positive change is not evidence of improvement unless it exceeds the seed/grade uncertainty "
                           "shown in the protocol table below (R2 SD across runs, where a model has more than one stored run, and the grade-bootstrap 95% CI). "
                           "The original and tuned models have different numbers of stored runs (see the Runs columns).")
    
                _pp = st.selectbox("Protocol to inspect", [p for p in m2.PROTOCOL_ORDER if p in _s2["protocols"] and p != "random_6fold"],
                                   format_func=lambda x: m2.PROTOCOL_SHORT[x], index=0, key="v2_protocol")
                _met = st.radio("Metric", ["R2", "MAE", "RMSE"], horizontal=True, key="v2_metric")
                _sub = _mt[_mt.protocol == _pp]
                _wide = _sub.pivot(index="family", columns="target", values=_met)[m2.TARGETS]
                _wide.columns = [m2.TARGET_SHORT[c] for c in _wide.columns]
                # Counts, range and SD are read per model from THIS protocol's own stored runs (never from another protocol).
                _pres = _s2["protocols"][_pp]["results"]
                _wide.insert(0, "Runs (this protocol)", [len(_pres[f]["seeds"]) for f in _wide.index])
                if _met == "R2":
                    for _t in m2.TARGETS:
                        _wide[m2.TARGET_SHORT[_t] + " SD across runs"] = [
                            rel.run_sd_text(rel.stored_runs(_pres[f]), _t) for f in _wide.index]
                        _wide[m2.TARGET_SHORT[_t] + " range across runs"] = [
                            rel.run_range_text(rel.stored_runs(_pres[f]), _t) for f in _wide.index]
                _wide.index = [rel.display_model_name(f) for f in _wide.index]
                st.dataframe(_wide.round(3), width='stretch')
                if _met == "R2":
                    _rel = _sub.pivot(index="family", columns="target", values="reliability")[m2.TARGETS]
                    _rel.columns = [m2.TARGET_SHORT[c] for c in _rel.columns]
                    _rel.index = [rel.display_model_name(f) for f in _rel.index]
                    with st.expander("Reliability labels with grade-bootstrap 95% CI of R2"):
                        _ci = _sub.assign(ci=_sub.apply(lambda r: f"{r.R2:.2f} [{r.R2_ci_lo:.2f}, {r.R2_ci_hi:.2f}]", axis=1)) \
                            .pivot(index="family", columns="target", values="ci")[m2.TARGETS]
                        _ci.columns = [m2.TARGET_SHORT[c] for c in _ci.columns]
                        _ci.index = [rel.display_model_name(f) for f in _ci.index]
                        st.dataframe(_ci, width='stretch')
                        st.dataframe(_rel, width='stretch')
                        st.caption("CI = cluster bootstrap over whole grades (1000 resamples) of the pooled out-of-fold R2 of the first "
                                   "seed. With only 24 grades (6 categories) these intervals are wide; labels are descriptive conventions.")
                if _pp.startswith("category_LOCO"):
                    st.caption("Leave-category-out holds out an ENTIRE material class (e.g. all polymers). Scores are far lower "
                               "than grade-wise scores and many are negative: the models do not extrapolate to new material classes.")
    
                st.markdown("**Default model per property on NESTED grade-wise metrics**")
                _e2 = m2.emsi_selection("grade_6fold", _s2)
                st.dataframe(pd.DataFrame([{"Property": t, "Default": rel.display_model_name(e["selected_family"]), "Runner-up": rel.display_model_name(e["runner_up"]),
                                            "R2": round(e["R2"], 3), "Reliability": e["reliability"],
                                            "P(winner > runner-up), grade bootstrap": (round(e["win_prob_vs_runner_up"], 2)
                                                                                         if e["win_prob_vs_runner_up"] is not None else None),
                                            "Decisive (>=0.95)": e["decisive"], "Note": rel.property_note(t)} for t, e in _e2["properties"].items()]),
                             width='stretch', hide_index=True)
                st.caption(rel.NO_BEST_MODEL_NOTE + " A win probability near 0.5 means the two models are statistically "
                           "indistinguishable on these 24 grades.")
    
                st.markdown("**Uncertainty: 90% prediction intervals, measured on held-out grades / categories**")
                _ct = m2.conformal_table(_s2)
                _cp = st.selectbox("Interval protocol", [p for p in ["grade_6fold", "category_LOCO_nocat"] if p in _ct.protocol.unique()],
                                   format_func=lambda x: m2.PROTOCOL_SHORT[x], key="v2_cov_protocol")
                _cs = _ct[(_ct.protocol == _cp) & (_ct.family.isin(m2.SELECTION_FAMILIES + ["RandomForest"]))]
                _cw = _cs.assign(label=_cs.interval.str.split(" ").str[0] + " / " + _cs.family.map(rel.display_model_name)) \
                    .pivot(index="label", columns="target", values="coverage")[m2.TARGETS]
                _cw.columns = [m2.TARGET_SHORT[c] for c in _cw.columns]
                st.dataframe(_cw.round(3), width='stretch')
                _worst = _cs[_cs.interval.str.startswith("grade")].assign(label=lambda d: d.family.map(rel.display_model_name)) \
                    .pivot(index="label", columns="target", values="worst_grade_coverage")[m2.TARGETS]
                _worst.columns = [m2.TARGET_SHORT[c] for c in _worst.columns]
                with st.expander("Worst single-grade coverage (conformal) - coverage is NOT uniform across grades"):
                    st.dataframe(_worst.round(3), width='stretch')
                st.caption("Nominal coverage is 0.90. 'grade-grouped conformal' uses residuals of models that never saw the grade; "
                           "'RF tree 5-95 band' is the original uncalibrated band. Averages hide grades with much lower coverage.")
    
                with st.expander("Hyper-parameters chosen by the inner grouped CV (counts over outer folds)"):
                    _hp = []
                    for fam in m2.SELECTION_FAMILIES + ["Ridge_tuned"]:
                        if fam in _s2["protocols"]["grade_6fold"]["results"]:
                            _ch = _s2["protocols"]["grade_6fold"]["results"][fam]["chosen_hyperparameters"]
                            _cnt = pd.Series([json.dumps(c["params"], sort_keys=True) for c in _ch]).value_counts()
                            for k, v in _cnt.items():
                                _hp.append({"Family": rel.display_model_name(fam), "Chosen configuration": k, "Outer folds": int(v)})
                    st.dataframe(pd.DataFrame(_hp), width='stretch', hide_index=True)
                _figd = ROOT / "outputs" / "v2_validation" / "figures"
                _newfig = ROOT / "outputs" / "phase2a" / "fig_gradewise_r2.png"
                if _newfig.exists():
                    st.image(str(_newfig), caption=rel.GRADEWISE_FIGURE_CAPTION)
                if (_figd / "fig_v2_tuned_vs_default.png").exists():
                    st.image(str(_figd / "fig_v2_tuned_vs_default.png"),
                             caption="Tuned vs original-configuration models, grade-wise 6-fold (error bars: SD across each model's stored runs)")
                _covfig = ROOT.joinpath(*rel.CLEAN_INTERVAL_FIGURE_PARTS)
                if _covfig.exists():
                    st.image(str(_covfig), caption=rel.INTERVAL_FIGURE_CAPTION)
    

    _cleanpdf = ROOT.joinpath(*rel.CLEAN_PDF_PARTS)
    if _cleanpdf.exists():
        with open(_cleanpdf, "rb") as f:
            st.download_button(rel.PDF_CURRENT_BUTTON, f, file_name="Material_Selection_Report_Grouped_Validation.pdf")
        st.caption(rel.PDF_CURRENT_CAPTION)


# =============================================================================
# RECONSTRUCTED / NEWLY WRITTEN ADDITION (everything below this line)
# Tabs 1-3 above are the original baseline dashboard (Tab 2 gained a validity warning; Tab 4 was
# rewritten in Phase 2 to show both validation protocols).
# Tabs 5-7 below integrate the reconstructed advanced modules (AHP-TOPSIS,
# application profiles, EMSI model selection, uncertainty quantification,
# custom Kernel-SHAP, recommendation explainability, risk-aware ranking,
# weight sensitivity, and the feedback / closed-loop prototype). None of
# this UI code was recovered from the original project; it is new,
# written per the documented spec.
# =============================================================================
from application_profiles import get_profile_weights, list_profiles, CRITERIA, BENEFIT_FLAGS
from recommend import recommend_materials_ahp_topsis
from uncertainty import predict_with_uncertainty
from shap_explainer import kernel_shap_values
from recommendation_explainer import explain_ranking, compare_top_two
from risk_ranking import risk_aware_rank
from topsis_sensitivity import sensitivity_analysis
from feedback_system import record_feedback, load_feedback
from closed_loop import propose_weight_adjustment
from preprocess import CATEGORICAL_COLS, TARGET_COLS

FEATURE_COLS_9 = [
    "Material_Category", "Density_g_cm3", "Melting_Point_C",
    "Max_Service_Temp_C", "Cost_USD_per_kg", "Corrosion_Resistance",
    "Machinability_Index_1to10", "Sustainability_Score_0to100", "Recyclability",
]


def _encode_rows(rows_df, encoders):
    enc = rows_df[FEATURE_COLS_9].copy()
    for c in CATEGORICAL_COLS:
        enc[c] = encoders[c].transform(enc[c])
    return enc


# ---------------- Tab 5: Advanced AHP-TOPSIS Recommendation ----------------
with tab5:
    st.subheader("Advanced Multi-Criteria Recommendation (AHP + TOPSIS)")
    st.caption("Select a predefined engineering application profile (AHP-derived weights) "
               "and rank candidates with a standard TOPSIS closeness coefficient, "
               "with explainability and a risk-aware variant.")

    profile_name = st.selectbox("Application Profile", list(list_profiles().keys()))
    st.caption(list_profiles()[profile_name])
    weights, ahp_result = get_profile_weights(profile_name)
    with st.expander("AHP weights & consistency check"):
        st.json({k: round(v, 3) for k, v in weights.items()})
        st.write(f"Consistency Ratio (CR): {ahp_result['consistency_ratio']:.3f}  "
                 f"({'consistent' if ahp_result['consistent'] else 'INCONSISTENT - CR >= 0.10'})")

    c1, c2, c3 = st.columns(3)
    with c1:
        at_min_tensile = st.number_input("Min Tensile Strength (MPa)", 0, 2000, 300, key="at_tensile")
        at_min_yield = st.number_input("Min Yield Strength (MPa)", 0, 2000, 200, key="at_yield")
    with c2:
        at_max_density = st.number_input("Max Density (g/cm3)", 0.0, 10.0, 5.0, key="at_density")
        at_max_cost = st.number_input("Max Cost (USD/kg)", 0.0, 100.0, 15.0, key="at_cost")
    with c3:
        at_min_temp = st.number_input("Min Service Temp Capability (C)", 0, 2500, 0, key="at_temp")
        at_top_n = st.slider("Number of results", 3, 20, 10, key="at_topn")

    if st.button("Run AHP-TOPSIS Ranking"):
        ranked, dmatrix, err = recommend_materials_ahp_topsis(
            weights, min_tensile=at_min_tensile, min_yield=at_min_yield,
            min_temp_capability=at_min_temp, max_cost=at_max_cost,
            max_density=at_max_density, top_n=at_top_n, df=df,
        )
        if err:
            st.error(err)
        else:
            st.session_state["at_ranked"] = ranked
            st.session_state["at_dmatrix"] = dmatrix
            st.session_state["at_weights"] = weights
            st.session_state["at_profile"] = profile_name

    if "at_ranked" in st.session_state:
        ranked = st.session_state["at_ranked"]
        dmatrix = st.session_state["at_dmatrix"]
        weights = st.session_state["at_weights"]
        st.dataframe(ranked, width='stretch')

        cand_dmatrix = dmatrix.loc[ranked.index]
        labels = ranked["Material_Name"].tolist()
        breakdown, summary = explain_ranking(cand_dmatrix, weights, BENEFIT_FLAGS, material_labels=labels)
        st.markdown(f"**Why this top pick?** {summary}")
        st.dataframe(breakdown, width='stretch')
        st.caption(compare_top_two(ranked, cand_dmatrix, weights, BENEFIT_FLAGS))

        colA, colB = st.columns(2)
        with colA:
            st.caption("Risk-aware ranking uses uncalibrated RF tree-percentile lower bounds (heuristic, advisory).")
            if st.button("Run Risk-Aware Ranking (advisory)"):
                if not models or scaler is None or encoders is None:
                    st.error("Models/scaler/encoders not available - cannot compute predicted "
                               "lower-bound properties for risk-aware ranking.")
                elif "RandomForest" not in models:
                    st.error("RandomForest model not available - risk-aware ranking requires "
                               "per-tree uncertainty from RandomForest.")
                else:
                    cand_rows = df[df["Material_ID"].isin(ranked.index)].set_index("Material_ID").loc[ranked.index]
                    X_cand = _encode_rows(cand_rows, encoders)
                    X_cand_scaled = scaler.transform(X_cand)
                    unc = predict_with_uncertainty(models["RandomForest"], X_cand_scaled, TARGET_COLS)
                    lower_bounds = {
                        "Tensile_Strength_MPa": unc["Tensile_Strength_MPa"]["lower"],
                        "Yield_Strength_MPa": unc["Yield_Strength_MPa"]["lower"],
                    }
                    risk_ranked, comparison = risk_aware_rank(cand_dmatrix, weights, BENEFIT_FLAGS, lower_bounds)
                    st.dataframe(risk_ranked, width='stretch')
                    if comparison["top1_changed"]:
                        st.caption(f"Risk-aware top pick differs from primary: "
                                   f"{comparison['primary_top1']} -> {comparison['risk_aware_top1']}. "
                                   f"Advisory only; does not change the primary ranking above.")
                    else:
                        st.success("Risk-aware ranking agrees with the primary top-1 pick. Advisory only.")
        with colB:
            if st.button("Run Weight Sensitivity Analysis"):
                sens_df, sens_summary = sensitivity_analysis(cand_dmatrix, weights, BENEFIT_FLAGS)
                st.write(f"Top-1 stability rate under +/-20% weight perturbations: "
                         f"{sens_summary['stability_rate']*100:.0f}%")
                st.dataframe(sens_df, width='stretch')

# ---------------- Tab 6: Uncertainty & SHAP ----------------
with tab6:
    st.subheader("Prediction Uncertainty & SHAP Explainability")
    if not models or scaler is None or encoders is None:
        st.error("Models, scaler or encoders are unavailable. Restore the saved files in "
                   "models/; do not retrain unless you intend to replace the historical baseline.")
    else:
        st.caption(rel.UNCERTAINTY_TAB_CAPTION)
        try:
            _sel = msel.selection_report("grouped")
            best_per_prop = {p: e["selected_model"] for p, e in _sel["properties"].items()}
            st.dataframe(pd.DataFrame([{"Property": p, "Default model": rel.display_model_name(e["selected_model"]),
                                        "Grade-wise R2": round(e["winner_R2"], 3),
                                        "Reliability": e["reliability_label"],
                                        "Tie within 1 SD": e.get("tie_within_1SD", False)}
                                       for p, e in _sel["properties"].items()]),
                         width='stretch', hide_index=True)
            st.caption(rel.UNCERTAINTY_TAB_TABLE_CAPTION)
        except FileNotFoundError as e:
            st.error(str(e))
            best_per_prop = None

        st.divider()
        st.caption("Pick a material row to see a Random-Forest tree-percentile band (UNCALIBRATED; no coverage "
                   "guarantee) and a Kernel-SHAP feature-attribution breakdown for Tensile Strength. SHAP explains what "
                   "the fitted model uses; it is not a causal or validated physical explanation.")
        material_choice = st.selectbox("Material row (by ID)", df["Material_ID"].tolist())
        if st.button("Explain Prediction"):
            row = df[df["Material_ID"] == material_choice]
            X_row = _encode_rows(row, encoders)
            X_row_scaled = scaler.transform(X_row)

            if "RandomForest" in models:
                unc = predict_with_uncertainty(models["RandomForest"], X_row_scaled, TARGET_COLS)
                ts = unc["Tensile_Strength_MPa"]
                st.write(f"Tensile Strength prediction interval: "
                         f"{ts['lower'][0]:.1f} - {ts['upper'][0]:.1f} MPa "
                         f"(mean {ts['mean'][0]:.1f} MPa).")
                st.caption(rel.user_facing_text(ts["interval_note"]))
                if v2_bundles and m2.available():
                    # V2: grade-grouped conformal interval (calibrated on residuals of models that never saw the grade).
                    _st = m2.emsi_selection()["properties"]["Tensile_Strength_MPa"]
                    _fam = _st["selected_family"]
                    if _fam in v2_bundles:
                        _pp2, _ll2, _hh2 = v2p.predict(v2_bundles[_fam], row)
                        _c6 = m2.load_summary()["protocols"]["grade_6fold"]["results"][_fam].get("conformal_90")
                        st.write(f"Conformal 90% interval for Tensile Strength ({rel.display_model_name(_fam)}): "
                                 f"{_ll2[0, 0]:.1f} - {_hh2[0, 0]:.1f} MPa (prediction {_pp2[0, 0]:.1f} MPa).")
                        st.caption("Calibrated with grade-held-out residuals; measured coverage on unseen grades "
                                   + (f"{_c6['coverage_mean'][0]:.2f}" if _c6 else "n/a")
                                   + " (nominal 0.90), but uneven across grades. This row belongs to the dataset the models were "
                                   "fit on, so the point prediction is in-sample; the interval width reflects typical "
                                   "unseen-grade error, not this row's own error.")

                bg = np.zeros(X_row_scaled.shape[1], dtype=float)  # background = this row's own scaled features as fallback
                shap_out = kernel_shap_values(
                    models["RandomForest"].predict, bg, X_row_scaled[0], target_index=0,
                )
                shap_df = pd.DataFrame({
                    "Feature": FEATURE_COLS_9,
                    "SHAP_Value": shap_out["phi"],
                }).sort_values("SHAP_Value", key=abs, ascending=False)
                st.dataframe(shap_df, width='stretch')
                st.caption(f"SHAP method: {shap_out['method']} enumeration over "
                           f"{shap_out['n_coalitions']} coalitions. "
                           f"Base value {shap_out['base_value']:.1f} + sum(SHAP) = "
                           f"{shap_out['base_value'] + shap_out['phi'].sum():.1f} "
                           f"(model output {shap_out['f_x']:.1f}).")
            else:
                st.error("RandomForest model not available for uncertainty/SHAP.")

# ---------------- Tab 7: Feedback / Closed-Loop ----------------
with tab7:
    st.subheader("Recommendation Feedback (prototype closed loop)")
    st.caption("Rate a recommended material as accepted/rejected. This is advisory: "
               "it proposes a weight nudge for review, it never auto-applies changes.")

    if "at_ranked" not in st.session_state:
        st.caption("Run the Advanced AHP-TOPSIS tab first to generate recommendations to rate.")
    else:
        ranked = st.session_state["at_ranked"]
        profile_name = st.session_state["at_profile"]
        weights = st.session_state["at_weights"]
        dmatrix = st.session_state["at_dmatrix"]

        fb_choice = st.selectbox("Material to rate", ranked.index.tolist(),
                                  format_func=lambda mid: f"{mid} - {ranked.loc[mid, 'Material_Name']}")
        rank_val = int(ranked.loc[fb_choice, "TOPSIS_Rank"])
        rating = st.radio("Rating", ["accept", "reject"], horizontal=True)
        comment = st.text_input("Optional comment")
        if st.button("Submit Feedback"):
            record_feedback(profile_name, fb_choice, rank_val, rating, comment)
            st.success("Feedback recorded to outputs/feedback_log.csv")

        st.divider()
        fb_log = load_feedback()
        if not fb_log.empty:
            st.dataframe(fb_log, width='stretch')
            if st.button("Propose Weight Adjustment from Feedback"):
                cand_dmatrix = dmatrix.loc[ranked.index]
                proposed, explanation = propose_weight_adjustment(weights, cand_dmatrix, BENEFIT_FLAGS)
                st.write(explanation)
                st.json({k: round(v, 3) for k, v in proposed.items()})
        else:
            st.caption("No feedback recorded yet.")

















