"""Streamlit interface for estimating twelve-month customer spending."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "clv_model.pkl"
TITLE = "Customer Lifetime Value Estimator"


def customer_value_band(spend):
    """Return the band, label colour, and marketing recommendation."""
    if spend < 10_000:
        return "Bronze", "orange", "Introductory discounts and product recommendations."
    if spend < 30_000:
        return "Silver", "gray", "Loyalty points, bundles, and repeat-purchase incentives."
    return "Gold", "yellow", "VIP benefits, exclusive offers, and early access."


def main():
    st.set_page_config(page_title=TITLE)
    st.title(TITLE)
    st.caption("Case Study 107 · Gradient Boosting")
    st.write("Enter the customer's activity to estimate their spending for the next 12 months.")

    with st.form("customer_details"):
        number_of_orders = st.number_input("Number of Orders", min_value=0, step=1)
        average_order_value = st.number_input(
            "Average Order Value (₹)", min_value=0.0, step=0.01, format="%.2f"
        )
        months_since_joining = st.number_input("Months Since Joining", min_value=1, step=1)
        return_count = st.number_input("Return Count", min_value=0, step=1)
        app_sessions = st.number_input("App Sessions", min_value=0, step=1)
        submitted = st.form_submit_button("Predict", type="primary")

    if not submitted:
        return

    customer = {
        "number_of_orders": number_of_orders,
        "average_order_value": average_order_value,
        "months_since_joining": months_since_joining,
        "return_count": return_count,
        "app_sessions": app_sessions,
    }
    # Check the values before sending the customer data to the model.
    if any(value < 0 for value in customer.values()):
        st.error("Enter non-negative values for all fields.")
        return
    if months_since_joining < 1:
        st.error("Months Since Joining must be at least 1.")
        return
    if return_count > number_of_orders:
        st.error("Return Count cannot exceed Number of Orders.")
        return

    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        st.error("The trained model is missing. Check that models/clv_model.pkl is in the project.")
        return

    # Use the column names in the exact order recorded when the model was fitted.
    feature_order = model.feature_names_in_.tolist()
    customer_input = pd.DataFrame([customer], columns=feature_order)
    prediction = float(model.predict(customer_input)[0])

    # Keep spending non-negative and assign the band using the displayed amount.
    spend = round(max(0.0, prediction), 2)
    band, colour, recommendation = customer_value_band(spend)
    st.metric("Estimated spending over the next 12 months", f"₹{spend:,.2f}")
    st.markdown(f"**Customer value band** · :{colour}-background[{band}]")
    st.markdown(f"**Marketing recommendation**  \n{recommendation}")


if __name__ == "__main__":
    main()
