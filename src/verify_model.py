"""Load the trained model and verify one sample spending prediction."""

from math import isfinite
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "clv_model.pkl"


def main():
    model = joblib.load(MODEL_PATH)
    print(f"Loaded model from {MODEL_PATH}")

    sample_customer = {
        "number_of_orders": 24,
        "average_order_value": 1400.00,
        "months_since_joining": 18,
        "return_count": 2,
        "app_sessions": 160,
    }

    # Scikit-learn stores the training column names and order in the fitted model.
    feature_order = model.feature_names_in_.tolist()
    if sorted(feature_order) != sorted(sample_customer):
        raise ValueError("The model must expect all five customer input features.")

    # Build a one-row DataFrame with columns in exactly the stored training order.
    sample_input = pd.DataFrame([sample_customer], columns=feature_order)
    prediction = float(model.predict(sample_input)[0])
    if not isfinite(prediction) or prediction < 0:
        raise ValueError(f"Expected a finite, non-negative prediction, got {prediction}.")

    print("Training feature order:", ", ".join(feature_order))
    print(f"Predicted spending over the next 12 months: ₹{prediction:,.2f}")
    print("Verification passed: the prediction is finite and non-negative.")


if __name__ == "__main__":
    main()
