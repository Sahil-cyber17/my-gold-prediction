import streamlit as st
import pandas as pd
import pickle
import os
import json
from datetime import date, datetime

loadmodel = None
try:
    pickle_in = open("picklemodels/goldpickle", 'rb')
    loadmodel = pickle.load(pickle_in)
except FileNotFoundError:
    loadmodel = None
except Exception:
    loadmodel = None

def prediction(input_da):
    if loadmodel is None:
        raise RuntimeError("Model not loaded. Please train a model with train_gold.py to create picklemodels/goldpickle.")
    prediction = loadmodel.predict(input_da)
    return prediction

# Constants
TROY_OUNCE_TO_GRAM = 31.1034768

def _to_per_gram(df: pd.DataFrame, model_unit: str) -> pd.DataFrame:
    converted = df.copy()
    if model_unit.endswith('_per_ounce'):
        factor = 1.0 / TROY_OUNCE_TO_GRAM
        for col in ['yhat', 'yhat_lower', 'yhat_upper']:
            if col in converted.columns:
                converted[col] = converted[col] * factor
    return converted

def _to_inr_per_g(df_usd_per_g: pd.DataFrame, usd_to_inr: float) -> pd.DataFrame:
    converted = df_usd_per_g.copy()
    for col in ['yhat', 'yhat_lower', 'yhat_upper']:
        if col in converted.columns:
            converted[col] = converted[col] * usd_to_inr
    return converted

st.title('Gold Price Predictor')
st.markdown('All predictions are for educational purposes.')

# Sidebar settings
if 'usd_inr' not in st.session_state:
    st.session_state.usd_inr = 84.0
st.sidebar.subheader('Settings')
st.session_state.usd_inr = st.sidebar.number_input(
    'USD → INR', 
    min_value=50.0, max_value=150.0, 
    value=float(st.session_state.usd_inr), step=0.1
)

if 'page' not in st.session_state:
    st.session_state.page = 'home'

def render_home():
    st.header('Choose a prediction mode')
    if loadmodel is None:
        st.error("No trained model found. Run: python train_gold.py (saves to picklemodels/goldpickle)")
        st.markdown("After training completes, refresh this page to use predictions.")
    col1, col2 = st.columns(2)
    with col1:
        if st.button('Single date prediction'):
            st.session_state.page = 'single'
            st.rerun()
    with col2:
        if st.button('Date range prediction'):
            st.session_state.page = 'range'
            st.rerun()

def render_single_date():
    st.header('Single date prediction')
    date_input = st.date_input("Enter a date:")
    if st.button("Predict"):
        try:
            input_date = pd.to_datetime(date_input)
            input_data = pd.DataFrame({'ds': [input_date]})
            predictions = prediction(input_data)

            # Normalize to per gram (assume model unit is USD_per_ounce by default)
            per_g = _to_per_gram(predictions, 'USD_per_ounce')
            # Convert to INR
            predictions_disp = _to_inr_per_g(per_g, float(st.session_state.usd_inr))

            price = predictions_disp['yhat'].values[0]
            upper_range = predictions_disp['yhat_upper'].values[0]
            lower_range = predictions_disp['yhat_lower'].values[0]
            st.subheader('Predicted Price:')
            st.write("Predicted (₹/g):", f"{price:.2f}")
            st.write("Upper (₹/g):", f"{upper_range:.2f}")
            st.write("Lower (₹/g):", f"{lower_range:.2f}")
        except Exception as ex:
            st.error(f"Could not generate prediction. Details: {ex}")
    if st.button("⬅ Back"):
        st.session_state.page = 'home'
        st.rerun()

def render_date_range():
    st.header('Date range prediction')
    start_date = st.date_input("Start Date")
    end_date = st.date_input("End Date")
    if st.button("Predict range"):
        try:
            date_range = pd.date_range(start=start_date, end=end_date)
            df = pd.DataFrame(date_range, columns=["ds"])
            predictions_range = prediction(df)

            per_g = _to_per_gram(predictions_range, 'USD_per_ounce')
            predictions_range_disp = _to_inr_per_g(per_g, float(st.session_state.usd_inr))

            st.subheader("Predicted Graph")
            chart_data = predictions_range_disp[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
            chart_data = chart_data.rename(columns={
                'yhat': 'Predicted (₹/g)',
                'yhat_lower': 'Lower (₹/g)',
                'yhat_upper': 'Upper (₹/g)'
            })
            chart_data.set_index('ds', inplace=True)
            st.line_chart(chart_data)

            st.subheader("Table")
            table = predictions_range_disp[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
            table = table.rename(columns={
                'ds': 'Date',
                'yhat': 'Predicted (₹/g)',
                'yhat_lower': 'Lower (₹/g)',
                'yhat_upper': 'Upper (₹/g)'
            })
            table = table.round(2)
            st.write(table)
        except Exception as ex:
            st.error(f"Could not generate predictions. Details: {ex}")
    if st.button("⬅ Back"):
        st.session_state.page = 'home'
        st.rerun()

if __name__ == "__main__":
    if st.session_state.page == 'home':
        render_home()
    elif st.session_state.page == 'single':
        render_single_date()
    elif st.session_state.page == 'range':
        render_date_range()
