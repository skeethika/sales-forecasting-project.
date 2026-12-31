import os
import joblib
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.write("App folder:", BASE_DIR)
st.write("Available files:", os.listdir(BASE_DIR))

model_path = os.path.join(
    BASE_DIR,
    "sales_forecasting_model.pkl"
)

if not os.path.exists(model_path):
    st.error("Model file is missing from the app folder.")
    st.stop()

model = joblib.load(model_path)




    
    
