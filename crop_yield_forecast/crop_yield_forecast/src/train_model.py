"""
train_model.py
--------------
Trains a RandomForestRegressor to predict crop yield (tons/hectare)
from weather, soil, and farm-management features.

Run:
    python src/train_model.py
"""

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH = os.path.join(BASE_DIR, "data", "crop_yield_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "crop_yield_model.joblib")

TARGET_COL = "yield_tons_per_ha"
NUMERIC_FEATURES = [
    "rainfall_mm", "avg_temperature_c", "soil_ph",
    "fertilizer_kg_per_ha", "irrigation_pct", "area_hectares",
]
CATEGORICAL_FEATURES = ["crop_type"]


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python src/generate_data.py` first "
            f"(or replace it with your own real-world crop yield CSV)."
        )
    return pd.read_csv(path)


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model),
    ])
    return pipeline


def train_and_evaluate():
    df = load_data()

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("=== Model Evaluation (on held-out test set) ===")
    print(f"MAE  : {mae:.3f} tons/ha")
    print(f"RMSE : {rmse:.3f} tons/ha")
    print(f"R^2  : {r2:.3f}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nModel saved -> {MODEL_PATH}")

    # Feature importance (approx, using the fitted RandomForest)
    try:
        feature_names = (
            NUMERIC_FEATURES
            + list(
                pipeline.named_steps["preprocessor"]
                .named_transformers_["cat"]
                .get_feature_names_out(CATEGORICAL_FEATURES)
            )
        )
        importances = pipeline.named_steps["model"].feature_importances_
        fi = sorted(zip(feature_names, importances), key=lambda x: -x[1])
        print("\nTop feature importances:")
        for name, imp in fi[:8]:
            print(f"  {name:<20s} {imp:.3f}")
    except Exception:
        pass

    return pipeline, {"mae": mae, "rmse": rmse, "r2": r2}


if __name__ == "__main__":
    train_and_evaluate()
