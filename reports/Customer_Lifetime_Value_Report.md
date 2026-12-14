# Gradient Boosting Customer Lifetime Value Estimator

**Case Study 107 · Module VIII – Dimensionality Reduction & Ensembles · CO5**

The project estimates how much an e-commerce customer will spend over the next 12 months. The dataset contains 700 synthetic customers. The five inputs measured through the prediction date are number of orders, average order value, months since joining, return count, and app sessions. The target is simulated purchase value before refunds during the following 12 months.

## Model comparison

Linear Regression learns a weighted sum of the inputs. Gradient Boosting Regressor builds decision trees that improve on earlier predictions. Both models trained on the same 560 customers and were evaluated on the same 140 test customers. Mean Absolute Error (MAE) is the average size of a prediction error in rupees.

| Model | Test MAE |
| --- | ---: |
| Linear Regression | ₹11,193.59 |
| Gradient Boosting Regressor | ₹9,075.17 |

Gradient Boosting was selected because its MAE was ₹2,118.42 lower on this synthetic test split.

## Customer value bands

| Band | Predicted 12-month spending | Marketing action |
| --- | --- | --- |
| Bronze | ₹0 to below ₹10,000 | Offer an introductory discount. |
| Silver | ₹10,000 to below ₹30,000 | Award loyalty points for a repeat purchase. |
| Gold | ₹30,000 and above | Give early access to new products. |

The Streamlit app accepts the five inputs and checks that the values are valid. When the user clicks **Predict**, it loads the saved model, arranges the inputs in training order, and displays the estimated spending, a coloured band label, and a marketing recommendation.
