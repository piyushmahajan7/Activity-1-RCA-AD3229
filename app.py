"""
Car Price Prediction Using Linear Regression
Activity 1 - RCA (AD3229)

Streamlit app version of RCA_Activity_1 (1).ipynb.
Same workflow as the notebook:
  1. Load "car data.csv" (301 rows)
  2. Drop duplicate records
  3. Features: Year, Present_Price, Driven_kms, Fuel_Type,
     Selling_type, Transmission, Owner
  4. One-Hot Encoding with pd.get_dummies(drop_first=True)
  5. 80/20 train-test split (random_state=42)
  6. Linear Regression, evaluated with MAE / MSE / RMSE / R2
"""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗", layout="centered")


@st.cache_resource
def train_model():
    """Train the exact model from the notebook and return it with its metrics."""
    df = pd.read_csv("car data.csv")
    df = df.drop_duplicates()

    X = df[["Year", "Present_Price", "Driven_kms",
            "Fuel_Type", "Selling_type", "Transmission", "Owner"]]
    y = df["Selling_Price"]

    X = pd.get_dummies(X, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "rows": len(df),
        "mae": mean_absolute_error(y_test, y_pred),
        "mse": mean_squared_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "r2": r2_score(y_test, y_pred),
    }
    return model, X_train.columns, metrics


model, feature_columns, metrics = train_model()

st.title("🚗 Car Price Prediction")
st.write(
    "Predicts the **selling price of a used car** (in ₹ lakhs) using "
    "**Linear Regression**, trained on the Car Price Prediction dataset."
)
st.caption("Activity 1 — RCA · AD3229 · Piyush Mahajan")

col1, col2, col3 = st.columns(3)
col1.metric("Dataset rows (after de-duplication)", metrics["rows"])
col2.metric("R² Score", f"{metrics['r2']:.3f}")
col3.metric("RMSE (₹ lakhs)", f"{metrics['rmse']:.2f}")

st.divider()
st.subheader("Enter car details")

left, right = st.columns(2)
with left:
    year = st.number_input("Manufacturing year", min_value=2003, max_value=2026, value=2014, step=1)
    present_price = st.number_input(
        "Present price (₹ lakhs)", min_value=0.1, max_value=100.0, value=5.59, step=0.01,
        help="Current ex-showroom price of the car, in lakhs. Example: 5.59 means ₹5.59 lakh.",
    )
    driven_kms = st.number_input("Kilometers driven", min_value=0, max_value=500000, value=27000, step=500)
    owner = st.selectbox("Number of previous owners", [0, 1, 2, 3], index=0)

with right:
    fuel_type = st.selectbox("Fuel type", ["Petrol", "Diesel", "CNG"])
    selling_type = st.selectbox("Seller type", ["Dealer", "Individual"])
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"])

if st.button("Predict Selling Price", type="primary", use_container_width=True):
    new_car = pd.DataFrame([{
        "Year": year,
        "Present_Price": present_price,
        "Driven_kms": driven_kms,
        "Owner": owner,
        "Fuel_Type": fuel_type,
        "Selling_type": selling_type,
        "Transmission": transmission,
    }])

    # Same encoding as training, aligned to the training columns
    new_car = pd.get_dummies(new_car)
    new_car = new_car.reindex(columns=feature_columns, fill_value=0)

    prediction = float(model.predict(new_car)[0])

    if prediction < 0:
        st.warning(
            "The model predicted a negative price for this combination, "
            "which means these inputs are outside the range it was trained on. "
            "Try values closer to a typical used car."
        )
        prediction = 0.0

    st.success(f"### Predicted Selling Price: ₹{prediction:.2f} Lakhs")

st.divider()
with st.expander("Model performance (test set, same as notebook)"):
    st.write(f"- **MAE:** {metrics['mae']:.4f}")
    st.write(f"- **MSE:** {metrics['mse']:.4f}")
    st.write(f"- **RMSE:** {metrics['rmse']:.4f}")
    st.write(f"- **R² Score:** {metrics['r2']:.4f}")
    st.caption(
        "80/20 train-test split with random_state=42, One-Hot Encoding "
        "(drop_first=True), Linear Regression — identical to the notebook."
    )
