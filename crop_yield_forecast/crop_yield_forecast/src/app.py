"""
app.py
------
Simple Streamlit web UI for the Crop Yield Forecast Tool.

Run:
    streamlit run src/app.py
"""

import os
import sys
import streamlit as st

sys.path.append(os.path.dirname(__file__))
from predict import predict_yield, VALID_CROPS, MODEL_PATH  # noqa: E402

st.set_page_config(page_title="Crop Yield Forecast Tool", page_icon="🌾", layout="centered")

st.title("🌾 Crop Yield Forecast Tool")
st.caption("A simple ML-powered tool to forecast crop yield from weather, soil, and farm-management inputs.")

if not os.path.exists(MODEL_PATH):
    st.error(
        "No trained model found. Please run the following from the project root first:\n\n"
        "```\npython src/generate_data.py\npython src/train_model.py\n```"
    )
    st.stop()

with st.form("yield_form"):
    col1, col2 = st.columns(2)

    with col1:
        crop_type = st.selectbox("Crop type", VALID_CROPS)
        rainfall_mm = st.slider("Seasonal rainfall (mm)", 100, 2500, 900)
        avg_temperature_c = st.slider("Average temperature (°C)", 10, 45, 26)
        soil_ph = st.slider("Soil pH", 4.5, 9.0, 6.5, step=0.1)

    with col2:
        fertilizer_kg_per_ha = st.slider("Fertilizer used (kg/ha)", 0, 300, 120)
        irrigation_pct = st.slider("Irrigation coverage (%)", 0, 100, 50)
        area_hectares = st.number_input("Farm area (hectares)", min_value=0.5, max_value=1000.0, value=5.0)

    submitted = st.form_submit_button("Forecast Yield")

if submitted:
    result = predict_yield(
        crop_type=crop_type,
        rainfall_mm=rainfall_mm,
        avg_temperature_c=avg_temperature_c,
        soil_ph=soil_ph,
        fertilizer_kg_per_ha=fertilizer_kg_per_ha,
        irrigation_pct=irrigation_pct,
        area_hectares=area_hectares,
    )

    st.subheader("📊 Forecast Result")
    m1, m2 = st.columns(2)
    m1.metric("Predicted Yield / Hectare", f"{result['predicted_yield_tons_per_ha']} t/ha")
    m2.metric("Predicted Total Yield", f"{result['predicted_total_yield_tons']} t")

    st.info(
        f"For a {area_hectares}-hectare {crop_type.lower()} farm with the given conditions, "
        f"the model forecasts approximately **{result['predicted_total_yield_tons']} tons** total yield."
    )
