import streamlit as st
import pickle
import numpy as np

# Load model & scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))  # remove if not used



# Page config
st.set_page_config(page_title="Crop Recommendation System", layout="centered")

st.title("🌾 Crop Recommendation System")
st.write("Enter soil and climate details to get the best crop recommendation")

# Input fields
N = st.number_input("Nitrogen (N)", 0, 200, 50)
P = st.number_input("Phosphorus (P)", 0, 200, 50)
K = st.number_input("Potassium (K)", 0, 200, 50)
temperature = st.number_input("Temperature (°C)", 0.0, 50.0, 25.0)
humidity = st.number_input("Humidity (%)", 0.0, 100.0, 60.0)
ph = st.number_input("Soil pH", 0.0, 14.0, 6.5)
rainfall = st.number_input("Rainfall (mm)", 0.0, 500.0, 100.0)

# Predict button
if st.button("🌱 Predict Crop"):
    features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

    features_scaled = scaler.transform(features)  # remove if no scaler
    prediction = model.predict(features_scaled)
    
    
    print(f"✅ Recommended Crop: *{prediction[0]}*")