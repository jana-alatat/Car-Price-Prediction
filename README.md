# Car Price Prediction Using Machine Learning

## Project Overview

This project predicts used car selling prices using Python and Machine Learning.

The analysis focuses on car-related features such as brand, present price, driven kilometers, fuel type, transmission, selling type, owner, and car age.

---

## Dataset

**Dataset:** `car_data.csv`

### Main Columns

- Car_Name
- Year
- Selling_Price
- Present_Price
- Driven_kms
- Fuel_Type
- Selling_type
- Transmission
- Owner

---

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib

---

## Project Workflow

1. Load the dataset.
2. Explore the dataset.
3. Check missing values.
4. Check duplicate rows.
5. Inspect car-related features.
6. Create the Car Age feature.
7. Extract the Brand feature from Car Name.
8. Separate features and target variable.
9. Preprocess categorical features using One-Hot Encoding.
10. Split the data into training and testing sets.
11. Train a Linear Regression model.
12. Train a Random Forest Regression model.
13. Evaluate the models using MAE, RMSE, and R².
14. Compare model performance.
15. Visualize actual vs predicted prices.
16. Visualize the distribution of car selling prices.
17. Predict the price of a new car.

---

## Visualizations

The project includes:

- Actual vs Predicted Car Prices
- Distribution of Car Selling Prices

---

## Key Insights

- Relationship between car features and selling prices
- Effect of car age and driven kilometers on price
- Comparison between Linear Regression and Random Forest
- Model performance using MAE, RMSE, and R²
- Predicted selling price of a new car

---

## How to Run

```bash
pip install pandas scikit-learn matplotlib
py car_price_prediction.py