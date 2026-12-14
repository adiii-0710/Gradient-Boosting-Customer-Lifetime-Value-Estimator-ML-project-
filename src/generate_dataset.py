"""Generate 700 synthetic customer snapshots and their future spending."""

from pathlib import Path

import numpy as np
import pandas as pd


CUSTOMER_COUNT = 700
RANDOM_SEED = 107
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "customers.csv"


def generate_dataset():
    rng = np.random.default_rng(RANDOM_SEED)

    # Simulate activity from signup up to a shared prediction date.
    months_since_joining = rng.integers(1, 61, size=CUSTOMER_COUNT)
    typical_monthly_orders = rng.gamma(2.0, 0.8, size=CUSTOMER_COUNT)
    number_of_orders = rng.poisson(typical_monthly_orders * months_since_joining)
    return_probability = rng.uniform(0.03, 0.22, size=CUSTOMER_COUNT)
    return_count = rng.binomial(number_of_orders, return_probability)
    app_sessions = rng.poisson(
        (4 + 3 * typical_monthly_orders) * months_since_joining
    )

    average_order_value = rng.lognormal(
        mean=np.log(1200), sigma=0.55, size=CUSTOMER_COUNT
    )
    average_order_value = np.clip(average_order_value, 250, 5000).round(2)
    average_order_value[number_of_orders == 0] = 0.0

    # Use only the snapshot to estimate the rate of future purchases.
    monthly_orders = number_of_orders / months_since_joining
    monthly_sessions = app_sessions / months_since_joining
    return_rate = return_count / np.maximum(number_of_orders, 1)
    # Each additional session has a smaller effect as engagement increases.
    engagement_bonus = 0.9 * (1 - np.exp(-monthly_sessions / 9))
    future_monthly_orders = 0.15 + 0.7 * monthly_orders + engagement_bonus
    future_monthly_orders *= np.where(months_since_joining < 6, 0.8, 1.0)
    future_monthly_orders *= np.where(return_rate > 0.20, 0.65, 1.0)

    # Draw the next twelve months separately. Customers can make zero purchases,
    # and those without a prior purchase use a baseline future basket of ₹1,200.
    future_orders = rng.poisson(12 * future_monthly_orders)
    basket_value = np.where(number_of_orders > 0, average_order_value, 1200)
    price_variation = np.clip(rng.normal(1.0, 0.15, size=CUSTOMER_COUNT), 0.6, 1.4)
    twelve_month_spend = (future_orders * basket_value * price_variation).round(2)

    return pd.DataFrame(
        {
            "customer_id": [f"C{number:04d}" for number in range(1, CUSTOMER_COUNT + 1)],
            "number_of_orders": number_of_orders,
            "average_order_value": average_order_value,
            "months_since_joining": months_since_joining,
            "return_count": return_count,
            "app_sessions": app_sessions,
            "twelve_month_spend": twelve_month_spend,
        }
    )


def main():
    customers = generate_dataset()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    customers.to_csv(OUTPUT_PATH, index=False, float_format="%.2f")

    print(f"Saved dataset to {OUTPUT_PATH}")
    print(f"Number of records: {len(customers)}")
    print(f"Column names: {', '.join(customers.columns)}")
    print("\nFirst five records:")
    print(customers.head().to_string(index=False))
    print("\nBasic descriptive statistics:")
    print(customers.describe().round(2).to_string())
    print("\nMissing value counts:")
    print(customers.isna().sum().to_string())
    print("\nNumerical minimum and maximum values:")
    print(customers.select_dtypes(include="number").agg(["min", "max"]).T.to_string())


if __name__ == "__main__":
    main()
