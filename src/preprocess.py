"""
Data preprocessing for the AI-Based Intelligent Material Selection System.
Loads the materials dataset, encodes categorical features, and prepares
train/test splits for property-prediction models.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

RAW_PATH = "data/materials_dataset.csv"

CATEGORICAL_COLS = ["Material_Category", "Corrosion_Resistance", "Recyclability"]
TARGET_COLS = [
    "Tensile_Strength_MPa", "Yield_Strength_MPa", "Hardness_HB",
    "Fatigue_Strength_MPa", "Thermal_Conductivity_W_mK"
]
DROP_COLS = ["Material_ID", "Material_Name", "Recommended_Application"]


def load_data(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def encode_categoricals(df: pd.DataFrame):
    df = df.copy()
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    return df, encoders


def build_feature_matrix(df: pd.DataFrame):
    """Returns X (features) for predicting mechanical properties.
    Features = design/composition-side columns; Targets = mechanical properties.
    """
    feature_cols = [
        "Material_Category", "Density_g_cm3", "Melting_Point_C",
        "Max_Service_Temp_C", "Cost_USD_per_kg", "Corrosion_Resistance",
        "Machinability_Index_1to10", "Sustainability_Score_0to100", "Recyclability"
    ]
    X = df[feature_cols]
    Y = df[TARGET_COLS]
    return X, Y, feature_cols


def get_train_test_split(test_size=0.2, random_state=42):
    df = load_data()
    df_enc, encoders = encode_categoricals(df)
    X, Y, feature_cols = build_feature_matrix(df_enc)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return {
        "X_train": X_train, "X_test": X_test,
        "X_train_scaled": X_train_scaled, "X_test_scaled": X_test_scaled,
        "Y_train": Y_train, "Y_test": Y_test,
        "scaler": scaler, "encoders": encoders,
        "feature_cols": feature_cols, "target_cols": TARGET_COLS,
        "raw_df": df, "encoded_df": df_enc,
    }


if __name__ == "__main__":
    bundle = get_train_test_split()
    print("Feature columns:", bundle["feature_cols"])
    print("Target columns:", bundle["target_cols"])
    print("Train shape:", bundle["X_train"].shape, "Test shape:", bundle["X_test"].shape)
