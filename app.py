import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model

# -------------------------------
# Load saved model and preprocessing tools
# -------------------------------
with open("wine_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

model = pickle.load(open("redwine_ann_model.pkl", "rb"))

# -------------------------------
# Streamlit App UI
# -------------------------------
st.title("🍷 Red Wine Quality Prediction App")
st.write("Enter the chemical properties of the wine below to predict its quality (on a scale of 3–8).")

# -------------------------------
# User input fields
# -------------------------------
fixed_acidity = st.number_input("Fixed Acidity", value=7.4)
volatile_acidity = st.number_input("Volatile Acidity", value=0.7)
citric_acid = st.number_input("Citric Acid", value=0.0)
residual_sugar = st.number_input("Residual Sugar", value=1.9)
chlorides = st.number_input("Chlorides", value=0.076)
free_sulfur_dioxide = st.number_input("Free Sulfur Dioxide", value=11.0)
total_sulfur_dioxide = st.number_input("Total Sulfur Dioxide", value=34.0)
density = st.number_input("Density", value=0.9978)
pH = st.number_input("pH", value=3.51)
sulphates = st.number_input("Sulphates", value=0.56)
alcohol = st.number_input("Alcohol", value=9.4)

# -------------------------------
# Predict quality
# -------------------------------
if st.button("Predict Quality"):
    input_data = np.array([[fixed_acidity, volatile_acidity, citric_acid, residual_sugar, chlorides,
                            free_sulfur_dioxide, total_sulfur_dioxide, density, pH, sulphates, alcohol]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict with ANN model
    y_pred_probs = model.predict(input_scaled)
    predicted_class = np.argmax(y_pred_probs, axis=1)[0]

    # Convert back to original wine quality scale (3–8)
    predicted_quality = predicted_class + 3

    # Quality interpretation
    quality_labels = {
        3: "Poor",
        4: "Below Average",
        5: "Average",
        6: "Good",
        7: "Very Good",
        8: "Excellent"
    }

    quality_text = quality_labels.get(predicted_quality, "Unknown")

    st.success(f"Predicted Wine Quality: {predicted_quality} — {quality_text}")

# -------------------------------
# Footer
# -------------------------------
st.info("Model trained using Artificial Neural Network (ANN) on the Red Wine dataset.")
