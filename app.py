import streamlit as st
import pandas as pd
import joblib

# Load model + encoders
model = joblib.load("mobile_price_model.pkl")
le_brand = joblib.load("brand_encoder.pkl")
le_5g = joblib.load("support5g_encoder.pkl")

st.title(" Mobile  Phone Price Prediction App")

# Inputs
brand_input = st.selectbox(
    "Brand",
    le_brand.classes_
)

ram = st.number_input("RAM (GB)", min_value=1, max_value=32)
storage = st.number_input("Storage (GB)", min_value=8, max_value=2048)
battery = st.number_input("Battery (mAh)", min_value=1000, max_value=7000)
support_5g_input = st.selectbox("5G Support", ["Yes", "No"])

# Encode inputs to match model format
brand_encoded = le_brand.transform([brand_input])[0]
support_5g_encoded = le_5g.transform([support_5g_input])[0]

# Build input dataframe with CORRECT column names
input_df = pd.DataFrame([{
    "brand": brand_encoded,
    "ram_gb": ram,
    "storage_gb": storage,
    "battery_mah": battery,
    "5g_support": support_5g_encoded
}])

if st.button("Predict Price"):
    predicted_price = model.predict(input_df)[0]
    st.success(f"Estimated Price: ${predicted_price:,.2f}")
