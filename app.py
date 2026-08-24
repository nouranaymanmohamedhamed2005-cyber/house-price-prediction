import streamlit as st
import pandas as pd
import joblib
import json
import os
import numpy as np

st.set_page_config(page_title="House Price Prediction", layout="centered")

st.title("🏠 House Price Prediction Dashboard")
st.write("Enter the property details below to predict the house price.")

@st.cache_resource
def load_resources():
    model = joblib.load("house_price.pkl")
    with open("locations.json", "r") as f:
        locations = json.load(f)
    return model, locations

try:
    model, locations = load_resources()
    
    col1, col2 = st.columns(2)
    
    with col1:
        location = st.selectbox("Location", locations)
        carpet_area = st.number_input("Carpet Area (sqft)", min_value=100, max_value=10000, value=1200)
        floor_num = st.number_input("Floor Number", min_value=-1, max_value=100, value=2)
        bathroom = st.number_input("Number of Bathrooms", min_value=1, max_value=10, value=2)

    with col2:
        balcony = st.number_input("Number of Balconies", min_value=0, max_value=5, value=1)
        furnishing = st.selectbox("Furnishing Status", ["Furnished", "Semi-Furnished", "Unfurnished"])
        transaction = st.selectbox("Transaction Type", ["New Property", "Resale"])
        ownership = st.selectbox("Ownership Type", ["Freehold", "Leasehold", "Power of Attorney"])
    
    facing = st.selectbox("Facing Direction", ["East", "West", "North", "South", "North-East", "North-West", "South-East", "South-West", "None"])

    if st.button("Predict Price", type="primary", use_container_width=True):
        input_data = pd.DataFrame([{
            "carpet_area_sqft": float(carpet_area),
            "floor_num": int(floor_num),
            "Bathroom": int(bathroom),
            "Balcony": int(balcony),
            "location_grouped": location,
            "Furnishing": furnishing,
            "Transaction": transaction,
            "Ownership": ownership,
            "facing": facing
        }])
        
        prediction = model.predict(input_data)
        
        if isinstance(prediction, (np.ndarray, list)):
            pred_value = float(prediction[0])
        else:
            pred_value = float(prediction)
            
        if pred_value >= 1e7:
            formatted_price = f"₹ {pred_value / 1e7:.2f} Cr"
        else:
            formatted_price = f"₹ {pred_value / 1e5:.2f} Lac"
            
        st.success(f"### 🎯 Predicted Price: {formatted_price}")

except Exception as e:
    st.error(f"Error loading model or files: {e}")
