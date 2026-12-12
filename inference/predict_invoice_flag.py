from pathlib import Path

import joblib
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "invoice_flagging" / "models"

FEATURE_NAMES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars",
]


def predict_invoice_flag(input_data: dict) -> dict:
    model = joblib.load(MODEL_DIR / "invoice_flagging_model.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")

    row = {
        "invoice_quantity": float(input_data["invoice_quantity"]),
        "invoice_dollars": float(input_data["invoice_dollars"]),
        "Freight": float(input_data["freight"]),
        "total_item_quantity": float(input_data["total_item_quantity"]),
        "total_item_dollars": float(input_data["total_item_dollars"]),
    }
    frame = pd.DataFrame([row])[FEATURE_NAMES]
    scaled = scaler.transform(frame)

    prediction = int(model.predict(scaled)[0])
    probability = model.predict_proba(scaled)[0][1]

    return {
        "invoice_flag": prediction,
        "risk_probability": round(float(probability) * 100, 2),
    }
