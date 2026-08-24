# ============================================================
# CAR PRICE PREDICTION USING MACHINE LEARNING
# ============================================================

# ------------------------------------------------------------
# 1. IMPORT LIBRARIES
# ------------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ------------------------------------------------------------
# 2. LOAD THE DATASET
# ------------------------------------------------------------

df = pd.read_csv("car_data.csv")

print("=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)

print(df.head())


# ------------------------------------------------------------
# 3. UNDERSTAND THE DATASET
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("DATASET SHAPE")
print("=" * 60)

print(df.shape)


print("\n" + "=" * 60)
print("COLUMN NAMES")
print("=" * 60)

print(df.columns.tolist())


print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

df.info()


# ------------------------------------------------------------
# 4. CHECK MISSING VALUES
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)

print(df.isnull().sum())


# ------------------------------------------------------------
# 5. CHECK DUPLICATES
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("DUPLICATE ROWS")
print("=" * 60)

print(df.duplicated().sum())


# ------------------------------------------------------------
# 6. COLLECT / INSPECT CAR-RELATED FEATURES
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("CAR-RELATED FEATURES")
print("=" * 60)

for column in df.columns:
    print("-", column)


# ------------------------------------------------------------
# 7. INSPECT CATEGORICAL FEATURES
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("FUEL TYPES")
print("=" * 60)

print(df["Fuel_Type"].unique())


print("\n" + "=" * 60)
print("SELLING TYPES")
print("=" * 60)

print(df["Selling_type"].unique())


print("\n" + "=" * 60)
print("TRANSMISSION TYPES")
print("=" * 60)

print(df["Transmission"].unique())


# ------------------------------------------------------------
# 8. FEATURE ENGINEERING
# ------------------------------------------------------------
# The dataset does not contain a direct "Car Age" column.
# We can calculate it from the Year column.
#
# Car Age = Current Year - Manufacturing Year
# ------------------------------------------------------------

CURRENT_YEAR = 2026

df["Car_Age"] = CURRENT_YEAR - df["Year"]


# ------------------------------------------------------------
# 9. EXTRACT BRAND FROM CAR NAME
# ------------------------------------------------------------
# The Car_Name column contains the car name.
# We use the first word as a simple brand extraction.
# ------------------------------------------------------------

df["Brand"] = df["Car_Name"].str.split().str[0]


print("\n" + "=" * 60)
print("EXTRACTED BRANDS")
print("=" * 60)

print(df["Brand"].head(10))


# ------------------------------------------------------------
# 10. DISPLAY THE NEW FEATURES
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("DATASET AFTER FEATURE ENGINEERING")
print("=" * 60)

print(
    df[
        [
            "Car_Name",
            "Brand",
            "Year",
            "Car_Age",
            "Driven_kms",
            "Present_Price",
            "Selling_Price"
        ]
    ].head()
)


# ------------------------------------------------------------
# 11. REMOVE UNNECESSARY COLUMNS
# ------------------------------------------------------------
# Car_Name has already been used to extract Brand.
# We don't need the original Car_Name for the model.
#
# Year is also less useful after creating Car_Age.
# We can keep either Year or Car_Age.
# Here we use Car_Age.
# ------------------------------------------------------------

df = df.drop(columns=["Car_Name", "Year"])


# ------------------------------------------------------------
# 12. DEFINE FEATURES (X) AND TARGET (y)
# ------------------------------------------------------------

X = df.drop("Selling_Price", axis=1)

y = df["Selling_Price"]


print("\n" + "=" * 60)
print("FEATURES USED FOR PREDICTION")
print("=" * 60)

print(X.columns.tolist())


print("\n" + "=" * 60)
print("TARGET")
print("=" * 60)

print("Selling_Price")


# ------------------------------------------------------------
# 13. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# ------------------------------------------------------------

numerical_features = [
    "Present_Price",
    "Driven_kms",
    "Owner",
    "Car_Age"
]

categorical_features = [
    "Brand",
    "Fuel_Type",
    "Selling_type",
    "Transmission"
]


print("\n" + "=" * 60)
print("NUMERICAL FEATURES")
print("=" * 60)

print(numerical_features)


print("\n" + "=" * 60)
print("CATEGORICAL FEATURES")
print("=" * 60)

print(categorical_features)


# ------------------------------------------------------------
# 14. PREPROCESSING
# ------------------------------------------------------------
# Machine Learning models cannot directly work with text
# categories such as Petrol, Diesel, Manual, etc.
#
# OneHotEncoder converts categorical values into numerical
# columns.
# ------------------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# ------------------------------------------------------------
# 15. TRAIN / TEST SPLIT
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


print("\n" + "=" * 60)
print("TRAIN / TEST DATA")
print("=" * 60)

print("Training samples:", X_train.shape[0])
print("Testing samples :", X_test.shape[0])


# ------------------------------------------------------------
# 16. LINEAR REGRESSION MODEL
# ------------------------------------------------------------

linear_regression_model = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("model", LinearRegression())
    ]
)


# Train the model

linear_regression_model.fit(X_train, y_train)


# Predict

linear_predictions = linear_regression_model.predict(X_test)


# ------------------------------------------------------------
# 17. EVALUATE LINEAR REGRESSION
# ------------------------------------------------------------

linear_mae = mean_absolute_error(
    y_test,
    linear_predictions
)

linear_rmse = mean_squared_error(
    y_test,
    linear_predictions
) ** 0.5

linear_r2 = r2_score(
    y_test,
    linear_predictions
)


print("\n" + "=" * 60)
print("LINEAR REGRESSION RESULTS")
print("=" * 60)

print("MAE :", linear_mae)
print("RMSE:", linear_rmse)
print("R²  :", linear_r2)


# ------------------------------------------------------------
# 18. RANDOM FOREST REGRESSION
# ------------------------------------------------------------

random_forest_model = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=200,
                random_state=42
            )
        )
    ]
)


# Train Random Forest

random_forest_model.fit(X_train, y_train)


# Predict

rf_predictions = random_forest_model.predict(X_test)


# ------------------------------------------------------------
# 19. EVALUATE RANDOM FOREST
# ------------------------------------------------------------

rf_mae = mean_absolute_error(
    y_test,
    rf_predictions
)

rf_rmse = mean_squared_error(
    y_test,
    rf_predictions
) ** 0.5

rf_r2 = r2_score(
    y_test,
    rf_predictions
)


print("\n" + "=" * 60)
print("RANDOM FOREST RESULTS")
print("=" * 60)

print("MAE :", rf_mae)
print("RMSE:", rf_rmse)
print("R²  :", rf_r2)


# ------------------------------------------------------------
# 20. COMPARE MODELS
# ------------------------------------------------------------

results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Random Forest"
    ],
    "MAE": [
        linear_mae,
        rf_mae
    ],
    "RMSE": [
        linear_rmse,
        rf_rmse
    ],
    "R2": [
        linear_r2,
        rf_r2
    ]
})


print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(results)


# ------------------------------------------------------------
# 21. VISUALIZE ACTUAL VS PREDICTED PRICES
# ------------------------------------------------------------

plt.figure(figsize=(8, 6)) #create a new figure, width 8, height 6

plt.scatter( #scatter plot yaani points, each point represents a car (mn test set)
    y_test,
    rf_predictions,
    alpha=0.7
)

plt.xlabel("Actual Selling Price")
plt.ylabel("Predicted Selling Price")
plt.title("Actual vs Predicted Car Prices")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
) #eza el points arebi mn el dashed line -> good prediction

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 22. FEATURE: PRICE DISTRIBUTION
# ------------------------------------------------------------

# How are the car prices distributed in our dataset?

plt.figure(figsize=(8, 6))

plt.hist(
    df["Selling_Price"],
    bins=30 # number of intervals elli badna neasem el asaar aalaya
) # Build a histogram using the Selling_Price column.

plt.xlabel("Selling Price")
plt.ylabel("Number of Cars")
plt.title("Distribution of Car Selling Prices")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 23. PREDICT THE PRICE OF A NEW CAR
# ------------------------------------------------------------

new_car = pd.DataFrame({
    "Present_Price": [5.5],
    "Driven_kms": [30000],
    "Fuel_Type": ["Petrol"],
    "Selling_type": ["Dealer"],
    "Transmission": ["Manual"],
    "Owner": [0],
    "Car_Age": [4],
    "Brand": ["Toyota"]
})


predicted_price = random_forest_model.predict(new_car)


print("\n" + "=" * 60)
print("NEW CAR PRICE PREDICTION")
print("=" * 60)

print(
    "Predicted Selling Price:",
    predicted_price[0]
)