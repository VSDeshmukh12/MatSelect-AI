import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# PHASE 2: plotting moved into main() so that merely IMPORTING this module (e.g. by
# run_full_verification.py) no longer regenerates/overwrites the existing plot PNGs.

def main():

    df = pd.read_csv("data/materials_dataset.csv")

    # 1. Category distribution
    plt.figure(figsize=(6, 4))
    df["Material_Category"].value_counts().plot(kind="bar", color="#3b6ea5")
    plt.title("Material Category Distribution")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("outputs/plot_category_distribution.png", dpi=150)
    plt.close()

    # 2. Tensile vs Density scatter (colored by category)
    plt.figure(figsize=(6, 4.5))
    categories = df["Material_Category"].unique()
    colors = plt.cm.tab10.colors
    for i, cat in enumerate(categories):
        sub = df[df["Material_Category"] == cat]
        plt.scatter(sub["Density_g_cm3"], sub["Tensile_Strength_MPa"],
                    s=10, alpha=0.6, label=cat, color=colors[i % 10])
    plt.xlabel("Density (g/cm3)")
    plt.ylabel("Tensile Strength (MPa)")
    plt.title("Tensile Strength vs Density by Category")
    plt.legend(fontsize=7, loc="upper right")
    plt.tight_layout()
    plt.savefig("outputs/plot_tensile_vs_density.png", dpi=150)
    plt.close()

    # 3. Model comparison (R2 across targets)
    with open("outputs/model_metrics.json") as f:
        metrics = json.load(f)

    targets = list(next(iter(metrics.values())).keys())
    model_names = list(metrics.keys())

    plt.figure(figsize=(7, 4.5))
    x = range(len(targets))
    width = 0.25
    for i, m in enumerate(model_names):
        r2_vals = [metrics[m][t]["R2"] for t in targets]
        plt.bar([xi + i * width for xi in x], r2_vals, width=width, label=m)
    plt.xticks([xi + width for xi in x], [t.replace("_", "\n") for t in targets], fontsize=7)
    plt.ylabel("R2 Score")
    plt.title("Model Performance Comparison (R2 by Property)\nORIGINAL random row-wise split - historical, leakage-prone; see grouped_validation/", fontsize=8)
    plt.legend(fontsize=8)
    plt.ylim(0.8, 1.02)
    plt.tight_layout()
    plt.savefig("outputs/plot_model_comparison.png", dpi=150)
    plt.close()

    # 4. Feature importance (Random Forest, first target as representative)
    import joblib
    rf = joblib.load("models/RandomForest.joblib")
    feature_cols = [
        "Material_Category", "Density_g_cm3", "Melting_Point_C",
        "Max_Service_Temp_C", "Cost_USD_per_kg", "Corrosion_Resistance",
        "Machinability_Index_1to10", "Sustainability_Score_0to100", "Recyclability"
    ]
    importances = rf.estimators_[0].feature_importances_  # Tensile_Strength_MPa estimator
    plt.figure(figsize=(6, 4))
    order = sorted(range(len(importances)), key=lambda i: importances[i])
    plt.barh([feature_cols[i] for i in order], [importances[i] for i in order], color="#5a9367")
    plt.title("Feature Importance - Tensile Strength Prediction (Random Forest)")
    plt.tight_layout()
    plt.savefig("outputs/plot_feature_importance.png", dpi=150)
    plt.close()

    print("Plots saved to outputs/")



if __name__ == "__main__":
    main()
