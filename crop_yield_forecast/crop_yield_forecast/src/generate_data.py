"""
generate_data.py
----------------
Generates a synthetic agricultural dataset for crop yield forecasting.
In a real project, this would be replaced by actual agricultural /
weather / soil data (e.g. from government agri-data portals, NOAA, or
Kaggle crop datasets).

Run:
    python src/generate_data.py
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

N_SAMPLES = 2000
CROPS = ["Wheat", "Rice", "Maize", "Cotton", "Sugarcane"]


def generate_dataset(n_samples: int = N_SAMPLES) -> pd.DataFrame:
    crop_type = np.random.choice(CROPS, size=n_samples)

    rainfall_mm = np.random.normal(900, 250, n_samples).clip(100, 2500)
    avg_temperature_c = np.random.normal(26, 4, n_samples).clip(10, 45)
    soil_ph = np.random.normal(6.5, 0.6, n_samples).clip(4.5, 9)
    fertilizer_kg_per_ha = np.random.normal(120, 40, n_samples).clip(0, 300)
    area_hectares = np.random.gamma(shape=2.0, scale=5.0, size=n_samples).clip(0.5, 100)
    irrigation_pct = np.random.uniform(0, 100, n_samples)

    # crop-specific base yield (tons/hectare) and sensitivity multipliers
    crop_base_yield = {
        "Wheat": 3.2, "Rice": 4.0, "Maize": 5.5, "Cotton": 1.8, "Sugarcane": 70.0
    }
    base = np.array([crop_base_yield[c] for c in crop_type])

    # A synthetic (but agronomically plausible) yield formula with noise
    rainfall_effect = 1 + 0.0004 * (rainfall_mm - 900) - 0.0000002 * (rainfall_mm - 900) ** 2
    temp_effect = 1 - 0.01 * np.abs(avg_temperature_c - 25)
    ph_effect = 1 - 0.15 * np.abs(soil_ph - 6.5)
    fert_effect = 1 + 0.002 * fertilizer_kg_per_ha - 0.000004 * fertilizer_kg_per_ha ** 2
    irrigation_effect = 1 + 0.002 * irrigation_pct

    noise = np.random.normal(1, 0.08, n_samples)

    yield_tons_per_ha = (
        base * rainfall_effect * temp_effect * ph_effect * fert_effect * irrigation_effect * noise
    ).clip(min=0.1)

    total_yield_tons = yield_tons_per_ha * area_hectares

    df = pd.DataFrame({
        "crop_type": crop_type,
        "rainfall_mm": rainfall_mm.round(1),
        "avg_temperature_c": avg_temperature_c.round(1),
        "soil_ph": soil_ph.round(2),
        "fertilizer_kg_per_ha": fertilizer_kg_per_ha.round(1),
        "irrigation_pct": irrigation_pct.round(1),
        "area_hectares": area_hectares.round(2),
        "yield_tons_per_ha": yield_tons_per_ha.round(2),
        "total_yield_tons": total_yield_tons.round(2),
    })

    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "crop_yield_data.csv")
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows -> {out_path}")
    print(df.head())
