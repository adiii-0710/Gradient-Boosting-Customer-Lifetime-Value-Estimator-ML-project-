# Gradient Boosting Customer Lifetime Value Estimator

**Case Study 107 · Module VIII – Dimensionality Reduction & Ensembles · CO5**

This project estimates how much an e-commerce customer will spend over the next 12 months from five pieces of information available on the prediction date. A Jupyter notebook compares Linear Regression and Gradient Boosting on 700 synthetic customers. A Streamlit form uses the saved Gradient Boosting model to show estimated spending, a customer value band, and a marketing recommendation.

## Technologies

| Technology | Used for |
| --- | --- |
| Python | Dataset generation, model training, and the app |
| NumPy and Pandas | Simulating data, reading the CSV, and preparing model inputs |
| Matplotlib | Exploratory plots in the notebook |
| scikit-learn | Splitting the data, training both regressors, and calculating MAE |
| Jupyter Notebook | Running and explaining the analysis step by step |
| Joblib | Saving and loading the trained model |
| Streamlit | Displaying the form, prediction, band, and recommendation |

## Folder structure

| Folder | Contents |
| --- | --- |
| `data/` | [customers.csv](data/customers.csv), the synthetic dataset |
| `notebooks/` | [customer_lifetime_value.ipynb](notebooks/customer_lifetime_value.ipynb), the analysis and model comparison |
| `models/` | [clv_model.pkl](models/clv_model.pkl), the fitted Gradient Boosting model |
| `app/` | [app.py](app/app.py), the Streamlit application |
| `reports/` | [Customer_Lifetime_Value_Report.md](reports/Customer_Lifetime_Value_Report.md), the short project report |
| `src/` | [generate_dataset.py](src/generate_dataset.py) and [verify_model.py](src/verify_model.py) |

## Installation

Open a terminal in the `customer-lifetime-value-estimator` folder. From the project root on macOS or Linux, create a virtual environment and install the dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas matplotlib "scikit-learn==1.6.1" jupyter streamlit joblib
```

The saved model was trained with scikit-learn 1.6.1. Keep that version when loading the model.

## Run the Streamlit application

With the virtual environment active, run this command from the project root.

```bash
python -m streamlit run app/app.py
```

Open the local URL printed in the terminal. Enter the five customer inputs and click **Predict**. Use non-negative values, at least one month since joining, and a return count no greater than the number of orders. The app reports the expected 12-month spend in rupees and assigns Bronze below ₹10,000, Silver from ₹10,000 to below ₹30,000, or Gold from ₹30,000. It also displays a marketing recommendation for the assigned band.

## Model and evaluation

Both models used the same 80/20 split of 560 training customers and 140 test customers. Mean Absolute Error (MAE) measures how far predictions are from the simulated spending on average, in rupees.

| Model | Test MAE |
| --- | ---: |
| Linear Regression | ₹11,193.59 |
| Gradient Boosting Regressor | ₹9,075.17 |

Gradient Boosting was selected because its test MAE was ₹2,118.42 lower on this split. The fitted model stores the order of the five training inputs, which the app reads when preparing a prediction.

The saved predictor contains the same Gradient Boosting regressor inside a scikit-learn wrapper. The regressor learns from the original spending values. When it estimates a negative amount, the wrapper returns ₹0. This adjustment affected one of the 700 customer predictions and none of the 140 test predictions.

Run `python src/verify_model.py` from the project root to load the saved model and check a sample prediction. To review the analysis, run `python -m notebook notebooks/customer_lifetime_value.ipynb`.

## Dataset columns

| Column | Meaning |
| --- | --- |
| `customer_id` | Unique synthetic identifier for each customer. Exclude it from the model inputs. |
| `number_of_orders` | Total orders placed from signup through the prediction date. |
| `average_order_value` | Mean value in rupees of orders placed by the prediction date, before refunds. Customers with no orders have a value of ₹0. |
| `months_since_joining` | Completed months from signup to the prediction date. |
| `return_count` | Number of past orders with a return recorded by the prediction date. Each order counts at most once. |
| `app_sessions` | Total app sessions from signup through the prediction date. |
| `twelve_month_spend` | Target. Total rupee value of purchases in the twelve months after the prediction date, before refunds. |

## Generation and assumptions

- NumPy generates synthetic values using seed `107`. Pandas assembles the dataset and saves it as a CSV. All customers share a prediction date and have been registered for 1 to 60 months.
- Customers are assigned different typical shopping rates. Longer histories generally contain more orders and sessions, and frequent shoppers tend to use the app more often. Each past order has a simulated chance of being returned, so returns cannot exceed orders. Historical average order values for customers with purchases range from ₹250 to ₹5,000.
- The script simulates future purchases after creating the historical features. It estimates future order frequency from past orders per month and past sessions per month. Extra sessions have a smaller effect at higher engagement levels. Tenure under six months and a historical return rate above 20% lower expected future order frequency.
- Future order counts vary randomly around the expected count. Future basket values vary around the historical average or a ₹1,200 baseline for customers with no prior orders. Zero future orders produce zero future spend. These assumptions describe the simulation, with no calibration to company records.
- The five input features use activity known by the prediction date. Future orders and basket values are used only to calculate the target, keeping future information out of the inputs.

## Regenerate the dataset

With the virtual environment active, run this command from the project root. It overwrites `data/customers.csv` with the reproducible synthetic dataset.

```bash
python src/generate_dataset.py
```

The script writes `data/customers.csv` and prints the row count, column names, first five rows, descriptive statistics, missing-value counts, and numeric ranges.
