import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

st.set_page_config(
    page_title="Sales Forecasting System",
    page_icon="📊",
    layout="wide"
)

st.title("AI-Based Sales Forecasting")
st.subheader("Revenue Prediction Using Machine Learning")

st.write("An intelligent system for analysing sales data and predicting future revenue.")

# Load trained model
model = joblib.load("sales_forecasting_model.pkl")

# Upload dataset
uploaded_file = st.file_uploader(
    "Upload your sales CSV dataset",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.success("Dataset uploaded successfully!")

    st.header("Dataset Overview")

    col1, col2 = st.columns(2)
    col1.metric("Total Records", len(data))
    col2.metric("Total Columns", len(data.columns))

    st.dataframe(data.head())

    st.header("Revenue Analysis")

    if "Revenue" in data.columns and "Month" in data.columns:
        revenue = data.groupby("Month")["Revenue"].sum()
        st.bar_chart(revenue)

    st.header("Future Revenue Prediction")

    data["Order Date"] = pd.to_datetime(
        data["Order Date"],
        dayfirst=True
    )

    monthly_data = data.groupby(
        data["Order Date"].dt.to_period("M")
    )["Revenue"].sum().reset_index()

    monthly_data.columns = ["month", "revenue"]
    monthly_data = monthly_data.sort_values("month")

    selected_date = st.date_input("Select prediction date")

    if st.button("Predict Revenue"):

        user_date = pd.to_datetime(selected_date)
        last_date = monthly_data["month"].max().to_timestamp()

        if user_date.to_period("M") <= last_date.to_period("M"):
            st.warning("Please select a month after the last month in your dataset.")

        else:
            time_index = (
                len(monthly_data)
                + (user_date.year - last_date.year) * 12
                + (user_date.month - last_date.month)
                - 1
            )

            input_data = pd.DataFrame({
                "month_number": [user_date.month],
                "year": [user_date.year],
                "time_index": [time_index]
            })

            if hasattr(model, "feature_names_in_"):
                input_data = input_data[list(model.feature_names_in_)]

            prediction = model.predict(input_data)[0]

            st.success("Revenue Prediction Completed!")

            st.metric(
                "Predicted Revenue",
                f"₹ {prediction:,.2f}"
            )

else:
    st.info("Please upload your sales dataset.")



    
    
