import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import numpy as np
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "sales_forecasting_model.pkl")

model = joblib.load(model_path)
st.set_page_config(
    page_title="Sales Forecasting System",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI-Based Sales Forecasting")
st.subheader("Revenue Prediction Using Machine Learning")

st.write(
    "An intelligent system for analysing sales data "
    "and predicting future revenue."
)

st.success("Linear Regression model loaded successfully!")

uploaded_file = st.file_uploader(
    "Upload your sales CSV dataset",
    type=["csv"]
)


    
    
