
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import numpy as np

st.set_page_config(
    page_title="Sales Forecasting System",
    page_icon="📊",
    layout="wide"
)

st.title("AI-Based Sales Forecasting")
st.subheader("Revenue Prediction Using Machine Learning")

st.write(
    "An intelligent system for analysing sales data "
    "and predicting future revenue."
)

# Load trained Linear Regression model
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "sales_forecasting_model.pkl")

model = joblib.load(model_path)

# Upload dataset
uploaded_file = st.file_uploader(
    "Upload your sales CSV dataset",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.success("Dataset uploaded successfully!")

    # Dataset overview
    st.header("Dataset Overview")

    col1, col2 = st.columns(2)

    col1.metric("Total Records", len(data))
    col2.metric("Total Columns", len(data.columns))

    st.dataframe(data.head())

    # Check required columns
    if "Order Date" not in data.columns or "Revenue" not in data.columns:
        st.error("Dataset must contain Order Date and Revenue columns.")

    else:

        data["Order Date"] = pd.to_datetime(
            data["Order Date"],
            dayfirst=True,
            errors="coerce"
        )

        data["Revenue"] = pd.to_numeric(
            data["Revenue"],
            errors="coerce"
        )

        data = data.dropna(subset=["Order Date", "Revenue"])

        # Monthly revenue
        monthly_data = data.groupby(
            data["Order Date"].dt.to_period("M")
        )["Revenue"].sum().reset_index()

        monthly_data.columns = ["month", "revenue"]
        monthly_data = monthly_data.sort_values("month").reset_index(drop=True)

        monthly_data["month_number"] = monthly_data["month"].dt.month

        monthly_data["time_index"] = np.arange(len(monthly_data))

        # Revenue analysis
        st.header("Revenue Analysis")

        st.bar_chart(
            monthly_data.set_index("month")["revenue"]
        )

        # Future revenue prediction
        st.header("Future Revenue Prediction")

        selected_date = st.date_input(
            "Select prediction date",
            value=pd.Timestamp("2026-01-01").date()
        )

        if st.button("Predict Revenue"):

            user_date = pd.Timestamp(selected_date)
            last_date = monthly_data["month"].max().to_timestamp()

            if user_date.to_period("M") <= last_date.to_period("M"):

                st.warning(
                    "Please select a month after the last month "
                    "in your dataset."
                )

            else:

                time_index = (
                    len(monthly_data)
                    + (user_date.year - last_date.year) * 12
                    + (user_date.month - last_date.month)
                    - 1
                )

                month_sin = np.sin(
                    2 * np.pi * user_date.month / 12
                )

                month_cos = np.cos(
                    2 * np.pi * user_date.month / 12
                )

                input_data = pd.DataFrame({
                    "time_index": [time_index],
                    "month_sin": [month_sin],
                    "month_cos": [month_cos]
                })

                prediction = model.predict(input_data)[0]

                st.success("Revenue Prediction Completed!")

                st.metric(
                    "Predicted Revenue",
                    f"₹ {prediction:,.2f}"
                )

else:

    st.info("Please upload your sales dataset.")




    
    
