from pathlib import Path

import joblib
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = (
    PROJECT_DIR
    / "freight_cost_prediction"
    / "models"
    / "predict_freight_model.pkl"
)


def predict_freight_cost(input_data: dict) -> dict:
    model = joblib.load(MODEL_PATH)
    frame = pd.DataFrame(
        [{"Dollars": float(input_data["Dollars"][0])}]
    )
    predicted = model.predict(frame)

    return {"Predicted_Freight": [float(predicted[0])]}
