# 🌾 Crop Yield Forecast Tool

A simple, beginner-friendly **Predictive Analytics** project that forecasts
crop yield (tons per hectare) based on weather, soil, and farm-management
inputs, using a Random Forest regression model.

## Project Structure
```
crop_yield_forecast/
├── data/
│   └── crop_yield_data.csv     # generated synthetic dataset
├── models/
│   └── crop_yield_model.joblib # trained model (created after training)
├── src/
│   ├── generate_data.py        # creates the synthetic dataset
│   ├── train_model.py          # trains & evaluates the model
│   ├── predict.py              # CLI for making predictions
│   └── app.py                  # Streamlit web UI
├── requirements.txt
└── README.md
```

## Features Used
| Feature | Description |
|---|---|
| `crop_type` | Wheat, Rice, Maize, Cotton, Sugarcane |
| `rainfall_mm` | Seasonal rainfall in millimetres |
| `avg_temperature_c` | Average temperature (°C) |
| `soil_ph` | Soil pH level |
| `fertilizer_kg_per_ha` | Fertilizer applied (kg/hectare) |
| `irrigation_pct` | % of farm area irrigated |
| `area_hectares` | Total farm area |

**Target:** `yield_tons_per_ha` (and derived `total_yield_tons`)

## Setup

```bash
cd crop_yield_forecast
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

**1. Generate the dataset** (synthetic — swap in real agri data if you have it):
```bash
python src/generate_data.py
```

**2. Train the model:**
```bash
python src/train_model.py
```
This prints MAE / RMSE / R² on a held-out test set and saves the trained
pipeline to `models/crop_yield_model.joblib`.

**3. Make predictions**

Command line:
```bash
python src/predict.py
```

Or launch the web app:
```bash
streamlit run src/app.py
```

## How It Works
1. **Data**: Synthetic dataset generated with agronomically-plausible
   relationships (e.g. yield rises with rainfall up to a point, then
   plateaus/declines; extreme temperatures and pH hurt yield).
2. **Preprocessing**: Numeric features are standardized; `crop_type` is
   one-hot encoded, all inside a single `sklearn` `Pipeline`.
3. **Model**: `RandomForestRegressor` — handles non-linear relationships
   well and needs little tuning.
4. **Evaluation**: MAE, RMSE, and R² on a held-out test split.
5. **Serving**: A CLI (`predict.py`) and a Streamlit UI (`app.py`) both
   reuse the same `predict_yield()` function.

## Extending This Project
- Replace `generate_data.py`'s synthetic data with a real dataset (e.g.
  government agricultural yield records, satellite NDVI data, or a
  Kaggle crop-yield dataset).
- Add more features: soil nitrogen/phosphorus/potassium levels,
  pesticide use, elevation, satellite vegetation indices.
- Try other models (XGBoost, LightGBM) and compare via cross-validation.
- Add model explainability (SHAP values) to explain individual predictions.
- Deploy `app.py` to Streamlit Community Cloud or containerize with Docker
  for cloud deployment (GCP Cloud Run / AWS ECS).
