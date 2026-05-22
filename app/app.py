"""
Calorie Burnt Prediction — Streamlit App
Run: streamlit run app/app.py
"""

import streamlit as st
import pickle
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Calorie Burnt Predictor",
    page_icon="🔥",
    layout="wide",
)

st.title("🔥 Calorie Burnt Predictor")
st.caption("ML-powered prediction based on your exercise & body metrics")

# ── Load model ────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "best_model.pkl")

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

artifact = load_model()

if artifact is None:
    st.error("Model not found. Please run `python train.py` first to train and save the model.")
    st.stop()

model    = artifact["model"]
scaler   = artifact["scaler"]
features = artifact["features"]
model_name = artifact.get("model_name", "ML Model")

# ── Sidebar — inputs ──────────────────────────────────────────────────────────
st.sidebar.header("Your details")

gender   = st.sidebar.selectbox("Gender", ["Male", "Female"])
age      = st.sidebar.slider("Age (years)", 15, 80, 25)
height   = st.sidebar.slider("Height (cm)", 140, 210, 170)
weight   = st.sidebar.slider("Weight (kg)", 40, 150, 70)

st.sidebar.header("Exercise details")
duration   = st.sidebar.slider("Duration (minutes)", 5, 120, 30)
heart_rate = st.sidebar.slider("Heart rate (BPM)", 60, 200, 100)
body_temp  = st.sidebar.slider("Body temperature (°C)", 37.0, 41.0, 38.5, step=0.1)

# ── Feature engineering ───────────────────────────────────────────────────────
gender_enc = 1 if gender == "Male" else 0
bmi        = weight / (height / 100) ** 2
hr_intensity = heart_rate / age

input_dict = {
    "Gender":              gender_enc,
    "Age":                 age,
    "Height":              height,
    "Weight":              weight,
    "Duration":            duration,
    "Heart_Rate":          heart_rate,
    "Body_Temp":           body_temp,
    "BMI":                 round(bmi, 2),
    "Heart_rate_intensity": round(hr_intensity, 3),
}

input_df = pd.DataFrame([input_dict])[features]

# ── Predict ───────────────────────────────────────────────────────────────────
tree_models = ("random forest", "gradient boosting", "xgboost")
if any(t in model_name.lower() for t in tree_models):
    prediction = model.predict(input_df)[0]
else:
    prediction = model.predict(scaler.transform(input_df))[0]

prediction = max(0, round(prediction, 1))

# ── Main layout ───────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Predicted calories burnt", f"{prediction} kcal", delta=None)
with col2:
    st.metric("BMI", f"{bmi:.1f}", delta=None)
with col3:
    hr_zone = ("Resting" if heart_rate < 70 else
               "Light"   if heart_rate < 100 else
               "Moderate" if heart_rate < 140 else
               "Hard"    if heart_rate < 170 else "Maximum")
    st.metric("Heart rate zone", hr_zone)

st.divider()

# ── Gauge bar ─────────────────────────────────────────────────────────────────
st.subheader("Calorie burn level")
max_ref = 400
pct = min(prediction / max_ref, 1.0)

color = "#9FE1CB" if pct < 0.33 else "#1D9E75" if pct < 0.66 else "#EF9F27"
st.markdown(
    f"""
    <div style="background:var(--secondary-background-color,#f0f2f6);border-radius:8px;height:20px;width:100%;">
      <div style="background:{color};border-radius:8px;height:20px;width:{pct*100:.1f}%;
                  transition:width 0.5s;display:flex;align-items:center;justify-content:flex-end;
                  padding-right:8px;box-sizing:border-box;">
        <span style="color:#fff;font-size:12px;font-weight:600;">{prediction} kcal</span>
      </div>
    </div>
    <div style="display:flex;justify-content:space-between;font-size:11px;
                color:gray;margin-top:4px;">
      <span>0</span><span>Low</span><span>Moderate</span><span>High</span><span>400+</span>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

# ── Feature importance (if tree model) ───────────────────────────────────────
# 
st.subheader("Input summary")
display = {
    "Gender": gender,
    "Age": f"{age} yrs",
    "Height": f"{height} cm",
    "Weight": f"{weight} kg",
    "BMI": f"{bmi:.1f}",
    "Duration": f"{duration} min",
    "Heart rate": f"{heart_rate} BPM",
    "Heart rate zone": hr_zone,
    "Body temp": f"{body_temp} °C",
}
for k, v in display.items():
    st.markdown(
        f'<div style="display:flex;justify-content:space-between;'
        f'padding:6px 0;border-bottom:0.5px solid rgba(128,128,128,0.2);">'
        f'<span style="color:gray;font-size:14px;">{k}</span>'
        f'<span style="font-weight:500;font-size:14px;">{v}</span></div>',
        unsafe_allow_html=True,
    )

st.divider()
st.caption(f"Model: {model_name} · Built with Scikit-learn & Streamlit")
