# app.py
import streamlit as st
import numpy as np
import pickle

st.set_page_config(page_title="Crack Growth Prediction", layout="centered")
st.title("🔧 Fatigue Crack Growth Prediction")
st.write("Predict final crack length using Paris Law ML Model")

# --------------------------
# Load Pickled Model
# --------------------------
with open("crack_growth_model.pkl", "rb") as f:
    model = pickle.load(f)

# --------------------------
# User Input
# --------------------------
st.subheader("Input Parameters")

initial_crack_mm = st.number_input("Initial Crack (mm)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)
stress_range_MPa = st.number_input("Stress Range (MPa)", min_value=1.0, max_value=500.0, value=100.0, step=1.0)
K_max_MPa_sqrt_m = st.number_input("K_max (MPa√m)", min_value=1.0, max_value=100.0, value=20.0, step=0.1)
Paris_C = st.number_input("Paris C", min_value=1e-14, max_value=1e-8, value=1e-12, format="%.2e")
Paris_m = st.number_input("Paris m", min_value=1.0, max_value=6.0, value=3.0, step=0.1)
num_cycles = st.number_input("Number of Cycles", min_value=1, max_value=int(1e8), value=int(1e5), step=1000)

# --------------------------
# Prediction
# --------------------------
if st.button("Predict Final Crack Length"):
    features = np.array([[initial_crack_mm, stress_range_MPa, K_max_MPa_sqrt_m,
                          Paris_C, Paris_m, num_cycles]])
    prediction = model.predict(features)[0]
    st.success(f"Predicted Final Crack Length: {prediction:.4f} mm")
