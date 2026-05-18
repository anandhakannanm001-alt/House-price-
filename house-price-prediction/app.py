import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from predict import load_model, predict_price  # noqa: E402

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")

st.title("House Price Predictor")
st.caption("Linear regression model trained on housing features")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        area = st.number_input("Area (sq ft)", min_value=500, max_value=20000, value=6000)
        bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
        bathrooms = st.number_input("Bathrooms", min_value=1, max_value=5, value=2)
        stories = st.number_input("Stories", min_value=1, max_value=5, value=2)
        parking = st.number_input("Parking spaces", min_value=0, max_value=5, value=2)

    with col2:
        mainroad = st.selectbox("Main road access", ["yes", "no"])
        guestroom = st.selectbox("Guest room", ["yes", "no"])
        basement = st.selectbox("Basement", ["yes", "no"])
        hotwaterheating = st.selectbox("Hot water heating", ["yes", "no"])
        airconditioning = st.selectbox("Air conditioning", ["yes", "no"])
        prefarea = st.selectbox("Preferred area", ["yes", "no"])
        furnishingstatus = st.selectbox(
            "Furnishing status",
            ["furnished", "semi-furnished", "unfurnished"],
        )

    submitted = st.form_submit_button("Predict price", type="primary")

if submitted:
    features = {
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "parking": parking,
        "mainroad": mainroad,
        "guestroom": guestroom,
        "basement": basement,
        "hotwaterheating": hotwaterheating,
        "airconditioning": airconditioning,
        "prefarea": prefarea,
        "furnishingstatus": furnishingstatus,
    }
    try:
        load_model()
        price = predict_price(features)
        st.success(f"Estimated price: **₹{price:,.0f}**")
    except FileNotFoundError:
        st.error("Model not found. Run `python src/train_model.py` from the project root.")

with st.expander("Model metrics"):
    metrics_path = ROOT / "models" / "metrics.json"
    if metrics_path.exists():
        st.json(metrics_path.read_text())
    else:
        st.info("Train the model to see evaluation metrics.")
