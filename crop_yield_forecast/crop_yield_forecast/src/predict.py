"""
predict.py
----------
Loads the trained model and predicts crop yield for new input data.

Usage (interactive CLI):
    python src/predict.py

Usage (as a module):
    from predict import predict_yield
    result = predict_yield(
        crop_type="Wheat", rainfall_mm=850, avg_temperature_c=24,
        soil_ph=6.4, fertilizer_kg_per_ha=110, irrigation_pct=60,
        area_hectares=10
    )
"""

import os
import joblib
import pandas as pd

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
MODEL_PATH = os.path.join(BASE_DIR, "models", "crop_yield_model.joblib")

VALID_CROPS = ["Wheat", "Rice", "Maize", "Cotton", "Sugarcane"]

_model = None


def _load_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run `python src/train_model.py` first."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_yield(
    crop_type: str,
    rainfall_mm: float,
    avg_temperature_c: float,
    soil_ph: float,
    fertilizer_kg_per_ha: float,
    irrigation_pct: float,
    area_hectares: float,
) -> dict:
    """Returns predicted yield per hectare and total yield for the given area."""
    model = _load_model()

    input_df = pd.DataFrame([{
        "rainfall_mm": rainfall_mm,
        "avg_temperature_c": avg_temperature_c,
        "soil_ph": soil_ph,
        "fertilizer_kg_per_ha": fertilizer_kg_per_ha,
        "irrigation_pct": irrigation_pct,
        "area_hectares": area_hectares,
        "crop_type": crop_type,
    }])

    yield_per_ha = float(model.predict(input_df)[0])
    total_yield = yield_per_ha * area_hectares

    return {
        "crop_type": crop_type,
        "predicted_yield_tons_per_ha": round(yield_per_ha, 2),
        "predicted_total_yield_tons": round(total_yield, 2),
    }


def _prompt(prompt_text, cast_fn, default=None):
    raw = input(f"{prompt_text}" + (f" [{default}]" if default is not None else "") + ": ").strip()
    if raw == "" and default is not None:
        return default
    return cast_fn(raw)


def run_cli():
    print("=== Crop Yield Forecast Tool ===")
    print(f"Available crops: {', '.join(VALID_CROPS)}\n")

    crop_type = input(f"Crop type {VALID_CROPS}: ").strip().title()
    while crop_type not in VALID_CROPS:
        crop_type = input(f"Please enter a valid crop from {VALID_CROPS}: ").strip().title()

    rainfall_mm = _prompt("Seasonal rainfall (mm)", float, 900)
    avg_temperature_c = _prompt("Average temperature (C)", float, 26)
    soil_ph = _prompt("Soil pH", float, 6.5)
    fertilizer_kg_per_ha = _prompt("Fertilizer used (kg/ha)", float, 120)
    irrigation_pct = _prompt("Irrigation coverage (%)", float, 50)
    area_hectares = _prompt("Farm area (hectares)", float, 5)

    result = predict_yield(
        crop_type=crop_type,
        rainfall_mm=rainfall_mm,
        avg_temperature_c=avg_temperature_c,
        soil_ph=soil_ph,
        fertilizer_kg_per_ha=fertilizer_kg_per_ha,
        irrigation_pct=irrigation_pct,
        area_hectares=area_hectares,
    )

    print("\n--- Forecast Result ---")
    print(f"Crop                     : {result['crop_type']}")
    print(f"Predicted yield / ha     : {result['predicted_yield_tons_per_ha']} tons/ha")
    print(f"Predicted total yield    : {result['predicted_total_yield_tons']} tons (for {area_hectares} ha)")


if __name__ == "__main__":
    run_cli()
