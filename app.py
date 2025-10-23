import streamlit as st
import pickle
import numpy as np

# Load the trained model and scaler
with open('house_price_model.pkl', 'rb') as file:
    model, scaler = pickle.load(file)

# Title and description
st.title(" House Price Prediction App")
st.write("Enter the details below to predict the estimated price of a house:")

# Input features
sqft_living = st.number_input(
    " Square Footage of Living Area",
    min_value=200, max_value=10000, value=1500
)

bedrooms = st.number_input(
    " Number of Bedrooms",
    min_value=1, max_value=10, value=3
)

bathrooms = st.number_input(
    " Number of Bathrooms",
    min_value=1.0, max_value=10.0, value=2.0
)

floors = st.number_input(
    " Number of Floors",
    min_value=1.0, max_value=3.0, value=1.0
)

# Prediction button
if st.button("🔮 Predict Price"):
    # Prepare the input for model
    input_data = np.array([[sqft_living, bedrooms, bathrooms, floors]])
    input_data_scaled = scaler.transform(input_data)

    # Make prediction
    predicted_price = model.predict(input_data_scaled)[0]

    # Display result
    st.success(
        f"🏡 The predicted price of the house is: ${predicted_price:,.2f}")
