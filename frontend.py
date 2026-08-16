# frontend.py
import os
import json
from pathlib import Path
import requests
import streamlit as st

# Configure page layout and style
st.set_page_config(
    page_title="Pima Diabetes Analytics Portal",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configuration from Environment Variables
API_URL = os.getenv("API_URL", "http://localhost:5002/predict")
API_KEY = os.getenv("API_KEY")  # Injected if Flask requires X-API-Key
METRICS_JSON_PATH = os.environ.get("METRICS_JSON_PATH", "/app/shared_artifacts/metrics.json")

# Clean Title banner
st.title("🩺 Patient Diabetes Risk Analytics Portal")
st.write("A professional clinical interface for real-time machine learning inference.")

# Layout: Split into Tabs for a cleaner look
tab_predict, tab_metrics = st.tabs(["🎯 Patient Inference Engine", "📊 Model Health & Metrics"])

# ==========================================
# TAB 1: PREDICTION ENGINE
# ==========================================
with tab_predict:
    st.subheader("Patient Clinical Metrics")
    st.info("💡 Adjust the medical metrics below to calculate the diagnostic probability.")

    # Wrap inputs inside a clean form structure
    with st.form("clinical_input_form"):
        # Grid layout: 4 columns for clean spacing
        row1_col1, row1_col2, row1_col3, row1_col4 = st.columns(4)
        row2_col1, row2_col2, row2_col3, row2_col4 = st.columns(4)

        with row1_col1:
            pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=3, step=1, 
                                          help="Number of times pregnant.")
        with row1_col2:
            glucose = st.number_input("Glucose level (mg/dL)", min_value=0, max_value=300, value=120,
                                          help="Plasma glucose concentration a 2 hours in an oral glucose tolerance test.")
        with row1_col3:
            blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=200, value=70,
                                          help="Diastolic blood pressure.")
        with row1_col4:
            skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20,
                                          help="Triceps skin fold thickness.")

        with row2_col1:
            insulin = st.number_input("Insulin Level (mu U/ml)", min_value=0, max_value=900, value=80,
                                          help="2-Hour serum insulin.")
        with row2_col2:
            bmi = st.number_input("Body Mass Index (BMI)", min_value=0.0, max_value=70.0, value=32.0, format="%.1f",
                                          help="Weight in kg/(height in m)^2.")
        with row2_col3:
            dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.35, format="%.3f",
                                          help="Diabetes likelihood score based on family history.")
        with row2_col4:
            age = st.number_input("Patient Age (Years)", min_value=0, max_value=120, value=33, step=1,
                                          help="Age in years.")

        # Submit button spanning the full container width
        submit_btn = st.form_submit_button("Execute AI Diagnostic Assessment", type="primary", use_container_width=True)

    if submit_btn:
        # Build exact key payload expected by your Flask API
        payload = {
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age
        }

        headers = {"Content-Type": "application/json"}
        if API_KEY:
            headers["X-API-Key"] = API_KEY

        with st.spinner("Processing mathematical inference vectors against Flask web node..."):
            try:
                response = requests.post(API_URL, json=payload, headers=headers)

                if response.status_code == 200:
                    result = response.json()
                    prediction = result.get("prediction", 0)
                    outcome = result.get("outcome", "unknown").upper()
                    probability = result.get("probability", 0.0)

                    st.markdown("---")
                    st.success("📊 Diagnostics Phase Completed Successfully")

                    # Highlight output utilizing distinctive coloring blocks
                    out_col1, out_col2 = st.columns(2)
                    
                    if prediction == 1:
                        with out_col1:
                            st.error(f"### 🚨 Classification: {outcome}")
                        with out_col2:
                            st.metric(label="Calculated Risk Probability", value=f"{probability * 100:.2f}%")
                    else:
                        with out_col1:
                            st.success(f"### ✅ Classification: {outcome}")
                        with out_col2:
                            st.metric(label="Calculated Risk Probability", value=f"{probability * 100:.2f}%")

                elif response.status_code == 400:
                    st.error(f"❌ Input validation rejected by API: {response.json().get('error')}")
                elif response.status_code == 401:
                    st.error("❌ Authentication signature failed. Verify your secret API keys.")
                elif response.status_code == 503:
                    st.warning("⏳ The prediction engine model is currently initializing. Try again shortly.")
                else:
                    st.error(f"❌ Backend returned an unexpected code ({response.status_code}): {response.text}")

            except requests.exceptions.ConnectionError:
                st.error(f"❌ Network routing error. Could not connect to Flask API node at: `{API_URL}`")

# ==========================================
# TAB 2: MODEL HEALTH & METRICS
# ==========================================
with tab_metrics:
    st.subheader("Production Training Context")
    st.write("This information displays local validation checkpoints created by your `train.py` run script.")

    metrics_file = Path(METRICS_JSON_PATH)
    if metrics_file.exists():
        try:
            with open(metrics_file, "r") as f:
                data = json.load(f)
            
            m_col1, m_col2 = st.columns(2)
            with m_col1:
                st.metric(label="Model Training Accuracy Score", value=f"{data.get('accuracy', 0.0) * 100:.2f}%")
            with m_col2:
                st.metric(label="Model Training F1-Score Metric", value=f"{data.get('f1_score', 0.0):.4f}")
                
            st.json(data)
        except Exception as e:
            st.error(f"Failed to read historical performance metrics data: {e}")
    else:
        st.caption(f"No snapshot file detected yet at `{METRICS_JSON_PATH}`. Ensure your `train.py` completes execution loops first.")
