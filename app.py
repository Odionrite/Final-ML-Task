import streamlit as st
import joblib
import pandas as pd
import numpy as np
from datetime import datetime

# --- 1. GLOBAL PAGE CONFIG ---
st.set_page_config(
    page_title="Wrexham Solar Yield AI",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional CSS Styling
st.markdown("""
    <style>
    .main { background-color: #f8fafc; }
    .stMetric { background-color: #ffffff; padding: 20px; border-radius: 12px; border: 1px solid #e2e8f0; box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1); }
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
    .stTabs [data-baseweb="tab"] { height: 50px; white-space: pre-wrap; background-color: #ffffff; border-radius: 8px 8px 0 0; gap: 1px; padding-left: 20px; padding-right: 20px; }
    .stTabs [aria-selected="true"] { background-color: #eff6ff; border-bottom: 2px solid #3b82f6; }
    </style>
    """, unsafe_allow_html=True)

# --- 2. ASSET LOADING (Root Directory) ---
@st.cache_resource
def load_assets():
    try:
        # Loading from root as per your GitHub structure
        model = joblib.load('wrexham_solar_model.pkl')
        scaler = joblib.load('wrexham_solar_scaler.pkl')
        feature_names = joblib.load('feature_names.pkl')
        return model, scaler, feature_names
    except Exception as e:
        st.error(f"⚠️ Model Loading Error: {e}")
        return None, None, None

model, scaler, feature_names = load_assets()

# --- 3. SIDEBAR: PARAMETER CONTROL ---
st.sidebar.image("https://img.icons8.com/fluency/96/solar-panel.png", width=80)
st.sidebar.title("System Controls")

with st.sidebar:
    st.markdown("### 🕒 Temporal Inputs")
    d = st.date_input("Operating Date", datetime.now())
    t = st.time_input("Operating Time", datetime.now())
    
    st.divider()
    
    st.markdown("### 🌍 Environmental Data")
    temp = st.slider("Ambient Temperature (°C)", -10.0, 45.0, 18.0, help="Local temperature at Wrexham site")
    irradiance = st.slider("Solar Irradiance (W/m²)", 0, 1200, 600, help="Direct solar radiation hitting panels")
    
    st.divider()
    
    st.markdown("### 🏗️ Plant Configuration")
    sys_cap = st.number_input("System Capacity (kWp)", min_value=1.0, value=5.0, step=0.5)

# --- 4. MAIN INTERFACE ---
st.title("☀️ Wrexham Solar Yield Forecasting System")
st.caption("Advanced Machine Learning Deployment | MSc Data Science | Wrexham University")

if model is not None:
    tab_predict, tab_diagnostics = st.tabs(["🚀 Yield Prediction", "🔍 Model Transparency"])

    # --- TAB 1: PREDICTION ---
    with tab_predict:
        # Prepare Data structures
        hr_val = t.hour + t.minute/60
        day_val = d.timetuple().tm_yday
        month_val = d.month

        # DYNAMIC MAPPING: Matches model training column names automatically
        raw_values = {
            "Irradiance": float(irradiance),
            "irradiance": float(irradiance),
            "Temperature": float(temp),
            "temperature": float(temp),
            "Temp_C": float(temp),
            "hour_sin": np.sin(2 * np.pi * hr_val / 24.0),
            "hour_cos": np.cos(2 * np.pi * hr_val / 24.0),
            "dayofyear_sin": np.sin(2 * np.pi * day_val / 365.0),
            "dayofyear_cos": np.cos(2 * np.pi * day_val / 365.0),
            "month_sin": np.sin(2 * np.pi * (month_val - 1) / 12.0),
            "month_cos": np.cos(2 * np.pi * (month_val - 1) / 12.0),
            "temp_irradiance_interaction": float(temp * irradiance),
            "irradiance_sq": float(irradiance ** 2)
        }

        try:
            # Build DataFrame using only features the model expects
            input_df = pd.DataFrame([{f: raw_values.get(f, 0) for f in feature_names}])
            
            # Inference
            scaled_input = scaler.transform(input_df)
            pred_idx = model.predict(scaled_input)[0]
            pred_probs = model.predict_proba(scaled_input)[0]
            
            yield_map = {0: "Low", 1: "Medium", 2: "High"}
            status_colors = {"High": "success", "Medium": "info", "Low": "warning"}
            result = yield_map[pred_idx]

            # Layout: Display Results
            col_left, col_right = st.columns([1.5, 1])

            with col_left:
                st.markdown("### 📊 Generation Forecast")
                st.write(f"Based on current environmental parameters, the predicted yield is:")
                
                # Dynamic Alert Box
                if result == "High":
                    st.success(f"## **{result} Yield Detected**")
                elif result == "Medium":
                    st.info(f"## **{result} Yield Detected**")
                else:
                    st.warning(f"## **{result} Yield Detected**")

                # Power Calculation Logic
                yield_factors = {"High": 0.85, "Medium": 0.50, "Low": 0.15}
                estimated_output = sys_cap * yield_factors[result] * (irradiance / 1000.0)
                
                st.metric(label="Estimated Power Output", value=f"{estimated_output:.2f} kW", delta=f"{result} Intensity")
                st.progress(min(estimated_output / sys_cap, 1.0))

            with col_right:
                st.markdown("### 🎯 Prediction Confidence")
                for i, prob in enumerate(pred_probs):
                    label = yield_map[i]
                    cols = st.columns([1, 4])
                    cols[0].write(f"**{label}**")
                    cols[1].progress(float(prob))
                    st.caption(f"Model certainty: {prob*100:.1f}%")

        except Exception as e:
            st.error(f"Feature Alignment Error: {e}")
            st.info(f"The model is looking for these features: {feature_names}")

    # --- TAB 2: DIAGNOSTICS ---
    with tab_diagnostics:
        st.subheader("🛠️ Model Architecture & Features")
        st.write("Current vector being processed by the XGBoost Champion Model:")
        st.dataframe(input_df, use_container_width=True)
        
        st.divider()
        
        c1, c2, c3 = st.columns(3)
        c1.metric("Pipeline Features", len(feature_names))
        c2.metric("Algorithm", "XGBoost")
        c3.metric("Backend", "Streamlit Cloud")

        st.info("""
        **Data Science Methodology:**
        - **Feature Engineering:** Inclusion of non-linear squared irradiance and temp-irradiance interactions.
        - **Handling Seasonality:** Cyclical encoding of time-series data using Sine/Cosine transforms.
        - **Class Balance:** Trained using SMOTE (Synthetic Minority Over-sampling) to optimize for 'High Yield' recall.
        """)

else:
    st.warning("⚠️ Critical: Model assets not found in root directory.")
    st.write("Ensure `wrexham_solar_model.pkl`, `wrexham_solar_scaler.pkl`, and `feature_names.pkl` are uploaded to your GitHub repository.")

# --- 5. FOOTER ---
st.markdown("---")
st.markdown(f"<div style='text-align: center; color: #94a3b8; font-size: 0.8rem;'>Odion Paul Ogiemudia | MSc Data Science Research | {datetime.now().year}</div>", unsafe_allow_html=True)