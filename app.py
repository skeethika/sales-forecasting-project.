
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

st.write(
    "An intelligent system for analysing "
    "sales data and predicting future revenue."
)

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

    # Revenue analysis
    st.header("Revenue Analysis")

    if 'Revenue' in data.columns:
        revenue = data.groupby('Month')['Revenue'].sum()
        st.bar_chart(revenue)

    # Prediction section
    st.header("Future Revenue Prediction")

    st.write(
        "The forecasting model will be connected "
        "in the next development step."
    )

    selected_date = st.date_input(
        "Select prediction date"
    )

    if st.button("Predict Revenue"):
        st.info(
            "Selected date: " + str(selected_date)
        )

else:
    st.info("Please upload your sales dataset.")
