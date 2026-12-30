import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Page configuration
st.set_page_config(
    page_title="California Housing Price Predictor",
    page_icon="🏠",
    layout="wide",
)

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup"]
TARGET = "MedHouseVal"
RANDOM_STATE = 42


@st.cache_data
def load_data():
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame[FEATURES + [TARGET]].copy()
    return df


@st.cache_resource
def train_model(df):
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    # Evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    n, p = X_test.shape
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

    metrics = {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "Adjusted R2": adj_r2,
    }

    # VIF calculation
    X_const = sm.add_constant(X)
    vif_df = pd.DataFrame({
        "Feature": FEATURES,
        "Coefficient (Scaled)": model.coef_,
        "VIF": [
            variance_inflation_factor(X_const.values, i + 1)
            for i in range(len(FEATURES))
        ],
    })

    return model, scaler, metrics, vif_df, y_test, y_pred


# Load data and train model
df = load_data()
model, scaler, metrics, vif_df, y_test, y_pred = train_model(df)

# Header
st.title("🏠 California Housing Price Predictor (MLR)")
st.markdown(
    "Multiple Linear Regression model trained on the **California Housing Dataset** "
    "(20,640 rows, 6 selected features) to predict Median House Value (`MedHouseVal` in $100,000s)."
)

# Tabs
tab_predict, tab_eval, tab_eda = st.tabs([
    "🔮 Predict House Value",
    "📊 Model Evaluation & Diagnostics",
    "📈 Exploratory Data Analysis",
])

# --- TAB 1: PREDICTION ---
with tab_predict:
    st.subheader("Enter Housing Features")
    col1, col2, col3 = st.columns(3)

    with col1:
        med_inc = st.number_input(
            "MedInc (Median Income in $10k)",
            min_value=0.5, max_value=15.0, value=3.53, step=0.1,
        )
        house_age = st.number_input(
            "HouseAge (Median House Age in years)",
            min_value=1.0, max_value=52.0, value=29.0, step=1.0,
        )

    with col2:
        ave_rooms = st.number_input(
            "AveRooms (Average Rooms per Household)",
            min_value=1.0, max_value=50.0, value=5.23, step=0.1,
        )
        ave_bedrms = st.number_input(
            "AveBedrms (Average Bedrooms per Household)",
            min_value=0.3, max_value=20.0, value=1.05, step=0.05,
        )

    with col3:
        population = st.number_input(
            "Population (Block Group Population)",
            min_value=3.0, max_value=36000.0, value=1166.0, step=50.0,
        )
        ave_occup = st.number_input(
            "AveOccup (Average Household Occupancy)",
            min_value=0.5, max_value=50.0, value=2.82, step=0.1,
        )

    if st.button("Predict Median House Value", type="primary"):
        input_df = pd.DataFrame([[
            med_inc, house_age, ave_rooms, ave_bedrms, population, ave_occup
        ]], columns=FEATURES)

        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0]
        prediction_clamped = max(0.0, prediction)

        st.divider()
        res_col1, res_col2 = st.columns(2)
        res_col1.metric("Predicted MedHouseVal ($100k)", f"{prediction_clamped:.3f}")
        res_col2.metric("Estimated Price (USD)", f"${prediction_clamped * 100_000:,.2f}")

# --- TAB 2: EVALUATION & DIAGNOSTICS ---
with tab_eval:
    st.subheader("Test Set Performance (80:20 Split)")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("MAE", f"{metrics['MAE']:.4f}")
    m2.metric("MSE", f"{metrics['MSE']:.4f}")
    m3.metric("RMSE", f"{metrics['RMSE']:.4f}")
    m4.metric("R² Score", f"{metrics['R2']:.4f}")
    m5.metric("Adjusted R²", f"{metrics['Adjusted R2']:.4f}")

    st.divider()
    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Coefficients & Multicollinearity (VIF)")
        st.dataframe(vif_df.style.format({"Coefficient (Scaled)": "{:.4f}", "VIF": "{:.2f}"}), use_container_width=True)

    with right_col:
        st.subheader("Residuals vs. Predicted Values")
        residuals = y_test - y_pred
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(y_pred, residuals, alpha=0.25, s=10, color="steelblue")
        ax.axhline(0, color="red", linestyle="--", linewidth=1.2)
        ax.set_xlabel("Predicted MedHouseVal ($100k)")
        ax.set_ylabel("Residuals")
        ax.set_title("Residual Plot")
        st.pyplot(fig)

# --- TAB 3: EDA ---
with tab_eda:
    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Summary Statistics")
    st.dataframe(df.describe().T, use_container_width=True)

    st.subheader("Correlation Heatmap")
    fig_corr, ax_corr = plt.subplots(figsize=(8, 5))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5, ax=ax_corr)
    ax_corr.set_title("Correlation Heatmap — California Housing Features & Target")
    st.pyplot(fig_corr)
