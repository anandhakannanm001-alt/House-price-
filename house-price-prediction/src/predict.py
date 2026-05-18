from pathlib import Path

import joblib
import pandas as pd

from preprocessing import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.pkl"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run train_model.py first."
        )
    return joblib.load(MODEL_PATH)


def predict_price(features: dict) -> float:
    model = load_model()
    frame = pd.DataFrame([features])[FEATURE_COLUMNS]
    return float(model.predict(frame)[0])


if __name__ == "__main__":
    sample = {
        "area": 6000,
        "bedrooms": 3,
        "bathrooms": 2,
        "stories": 2,
        "parking": 2,
        "mainroad": "yes",
        "guestroom": "no",
        "basement": "no",
        "hotwaterheating": "no",
        "airconditioning": "yes",
        "prefarea": "yes",
        "furnishingstatus": "semi-furnished",
    }
    price = predict_price(sample)
    print(f"Predicted price: {price:,.0f}")
