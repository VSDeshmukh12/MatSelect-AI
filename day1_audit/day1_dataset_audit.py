"""Day 1 READ-ONLY dataset audit. Does not modify data/. Run from project root:
python day1_audit/day1_dataset_audit.py  -> prints findings, writes day1_audit/dataset_audit.json"""
import json, hashlib, re
import numpy as np, pandas as pd

P = "data/materials_dataset.csv"
df = pd.read_csv(P)
num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
out = {"sha256": hashlib.sha256(open(P, "rb").read()).hexdigest(), "shape": list(df.shape)}

# --- integrity
out["nulls"] = int(df.isna().sum().sum())
out["dup_ids"] = int(df.Material_ID.duplicated().sum())
out["dup_rows_ignoring_id"] = int(df.drop(columns="Material_ID").duplicated().sum())
out["whitespace_names"] = int((df.Material_Name != df.Material_Name.str.strip()).sum())
ids = df.Material_ID.str[3:].astype(int)
out["id_sequential"] = bool((ids.values == np.arange(1, len(df) + 1)).all())
out["id_order_is_grade_shuffled"] = bool((df.Material_Name != df.Material_Name.shift()).mean() > 0.5)
g = df.groupby("Material_Name")
out["grade_category_consistent"] = bool((g.Material_Category.nunique() == 1).all())
out["grade_application_unique_counts"] = g.Recommended_Application.nunique().to_dict()
out["grade_corrosion_unique"] = g.Corrosion_Resistance.nunique().to_dict()
out["grade_recyclability_unique"] = g.Recyclability.nunique().to_dict()
print("grade -> category:\n", g.Material_Category.first().to_string())
print("apps per grade:\n", g.Recommended_Application.unique().to_string())

# --- variance structure: how much of each column is grade identity (eta^2)
eta = {}
within_cv = {}
for c in num:
    tot = ((df[c] - df[c].mean()) ** 2).sum()
    btw = (g[c].transform("mean") - df[c].mean()).pow(2).sum()
    eta[c] = float(btw / tot)
    within_cv[c] = float((g[c].std() / g[c].mean().abs()).median())
out["eta_squared_by_grade"] = eta
out["median_within_grade_CV"] = within_cv
print("\neta^2 (share of variance explained by grade identity):")
for c in num: print(f"  {c:30s} eta2={eta[c]:.3f}  median within-grade CV={within_cv[c]:.3f}")

# --- within-grade residual correlations (independent noise?)
res = df[num] - g[num].transform("mean")
corr = res.corr()
tg = ["Tensile_Strength_MPa", "Yield_Strength_MPa", "Hardness_HB", "Fatigue_Strength_MPa", "Thermal_Conductivity_W_mK"]
feat = ["Density_g_cm3", "Melting_Point_C", "Max_Service_Temp_C", "Cost_USD_per_kg", "Machinability_Index_1to10", "Sustainability_Score_0to100"]
offd = corr.values[np.triu_indices(len(num), 1)]
out["within_grade_residual_corr_abs_mean"] = float(np.abs(offd).mean())
out["within_grade_residual_corr_target_vs_target"] = corr.loc[tg, tg].round(2).to_dict()
out["within_grade_residual_corr_feature_vs_target_max_abs"] = float(corr.loc[feat, tg].abs().values.max())
print("\nwithin-grade residual corr, targets:\n", corr.loc[tg, tg].round(2).to_string())
print("max |within-grade corr| feature vs target:", out["within_grade_residual_corr_feature_vs_target_max_abs"])

# --- physical-consistency violations
viol = {
    "yield > tensile": int((df.Yield_Strength_MPa > df.Tensile_Strength_MPa).sum()),
    "fatigue > tensile": int((df.Fatigue_Strength_MPa > df.Tensile_Strength_MPa).sum()),
    "fatigue > yield": int((df.Fatigue_Strength_MPa > df.Yield_Strength_MPa).sum()),
    "service temp > melting point": int((df.Max_Service_Temp_C > df.Melting_Point_C).sum()),
    "service temp > 0.9*melting": int((df.Max_Service_Temp_C > 0.9 * df.Melting_Point_C).sum()),
    "non-positive numeric": int((df[num] <= 0).sum().sum()),
}
out["violations"] = viol
vg = df.assign(y_gt_t=df.Yield_Strength_MPa > df.Tensile_Strength_MPa, f_gt_y=df.Fatigue_Strength_MPa > df.Yield_Strength_MPa,
               st_gt_mp=df.Max_Service_Temp_C > df.Melting_Point_C).groupby("Material_Name")[["y_gt_t", "f_gt_y", "st_gt_mp"]].sum()
out["violations_by_grade_nonzero"] = vg[(vg > 0).any(axis=1)].to_dict()
print("\nviolations:", viol); print(vg[(vg > 0).any(axis=1)].to_string())

# --- grade-mean table vs APPROXIMATE typical engineering values (from general knowledge; NOT verified
#     against Callister or any cited source in this audit). Only to prioritise what must be sourced.
ref = {  # density g/cm3, E GPa, k W/mK, Tm C (approximate typical / range midpoints)
 "Aluminum 6061": (2.70, 69, 167, 650), "Aluminum 7075": (2.81, 72, 130, 635), "Copper": (8.96, 120, 400, 1085),
 "Brass": (8.5, 100, 110, 930), "Stainless Steel 304": (8.0, 193, 16, 1450), "Stainless Steel 316": (8.0, 193, 16, 1400),
 "Low Carbon Steel": (7.85, 205, 50, 1500), "Medium Carbon Steel": (7.85, 205, 48, 1480), "High Carbon Steel": (7.85, 205, 46, 1450),
 "Cast Iron": (7.2, 110, 50, 1200), "Titanium Ti-6Al-4V": (4.43, 114, 6.7, 1650), "Magnesium AZ31": (1.77, 45, 96, 630),
 "Nickel Alloy Inconel 625": (8.44, 205, 9.8, 1350), "Alumina Ceramic (Al2O3)": (3.9, 380, 30, 2050),
 "Zirconia Ceramic (ZrO2)": (5.7, 205, 2.5, 2700), "Silicon Carbide (SiC)": (3.2, 410, 120, 2700),
 "Polyethylene HDPE": (0.95, 0.9, 0.45, 130), "Polypropylene": (0.90, 1.5, 0.2, 165), "Polycarbonate": (1.2, 2.4, 0.2, 230),
 "Nylon 6/6": (1.14, 2.8, 0.25, 265), "PTFE (Teflon)": (2.2, 0.5, 0.25, 327),
 "Carbon Fiber Reinforced Polymer (CFRP)": (1.6, 100, 5, None), "Glass Fiber Reinforced Polymer (GFRP)": (1.9, 30, 0.4, None),
 "Aluminum Metal Matrix Composite": (2.8, 100, 150, 600)}
gm = g[["Density_g_cm3", "Elastic_Modulus_GPa", "Thermal_Conductivity_W_mK", "Melting_Point_C", "Tensile_Strength_MPa", "Yield_Strength_MPa", "Hardness_HB", "Fatigue_Strength_MPa", "Max_Service_Temp_C", "Cost_USD_per_kg"]].mean()
rows = []
for k, (d, e, t, m) in ref.items():
    r = gm.loc[k]
    rows.append({"grade": k, "rho": round(r.Density_g_cm3, 2), "rho_ref~": d, "E": round(r.Elastic_Modulus_GPa, 1), "E_ref~": e,
                 "k": round(r.Thermal_Conductivity_W_mK, 2), "k_ref~": t, "Tm": round(r.Melting_Point_C), "Tm_ref~": m,
                 "UTS": round(r.Tensile_Strength_MPa), "YS": round(r.Yield_Strength_MPa), "HB": round(r.Hardness_HB), "FS": round(r.Fatigue_Strength_MPa),
                 "Tmax": round(r.Max_Service_Temp_C), "cost": round(r.Cost_USD_per_kg, 2)})
T = pd.DataFrame(rows)
out["grade_means_vs_approx_reference"] = rows
pd.set_option("display.width", 250)
print("\nGRADE MEANS vs approximate reference (not verified):\n", T.to_string(index=False))
flag = []
for r in rows:
    for a, b, nm in [("rho", "rho_ref~", "density"), ("E", "E_ref~", "modulus"), ("k", "k_ref~", "thermal cond"), ("Tm", "Tm_ref~", "melting")]:
        if r[b] and r[a] and (r[a] / r[b] > 1.5 or r[a] / r[b] < 1 / 1.5):
            flag.append(f"{r['grade']}: {nm} {r[a]} vs ~{r[b]}")
out["factor_1p5_deviations_from_approx_reference"] = flag
print("\nDeviations > x1.5 from approximate reference:"); [print("  ", f) for f in flag]

# --- hardness scale
hb = g.Hardness_HB.agg(["mean", "min", "max"]).round(0)
out["hardness_HB_by_grade"] = hb.to_dict("index")
out["rows_hardness_gt_700"] = int((df.Hardness_HB > 700).sum())
print("\nHardness_HB by grade:\n", hb.sort_values("mean").to_string())

# --- ratio structure
df["ys_ts"] = df.Yield_Strength_MPa / df.Tensile_Strength_MPa
df["fs_ts"] = df.Fatigue_Strength_MPa / df.Tensile_Strength_MPa
rat = df.groupby("Material_Category")[["ys_ts", "fs_ts"]].agg(["mean", "min", "max"]).round(2)
print("\nratios by category:\n", rat.to_string())
out["ratio_by_category"] = {f"{a}_{b}": v for (a, b), v in rat.to_dict().items()}
# same-grade targets: sampling distribution shape
from scipy import stats
sh = {}
for c in ["Tensile_Strength_MPa", "Density_g_cm3", "Thermal_Conductivity_W_mK"]:
    z = (res[c] / g[c].transform("std")).dropna()
    sh[c] = {"skew": float(stats.skew(z)), "excess_kurtosis": float(stats.kurtosis(z)), "ks_vs_normal_p": float(stats.kstest(z, "norm").pvalue)}
out["within_grade_residual_shape"] = sh
print("\nwithin-grade residual shape:", sh)
# categorical coding
for c in ["Corrosion_Resistance", "Recyclability", "Material_Category"]:
    print(c, df[c].value_counts().to_dict())
print("rows per category:", df.Material_Category.value_counts().to_dict(), "| grades per category:", g.Material_Category.first().value_counts().to_dict())
print("sustainability range", df.Sustainability_Score_0to100.min(), df.Sustainability_Score_0to100.max(),
      "| #distinct sustainability values", df.Sustainability_Score_0to100.nunique())
json.dump(out, open("day1_audit/dataset_audit.json", "w"), indent=2, default=str)
