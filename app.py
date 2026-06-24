"""
==========================================================
HEART DISEASE PREDICTION - STREAMLIT WEB APP
==========================================================
Run with:
    streamlit run app.py

Required files in same folder:
    heart_disease_model.pkl
    scaler.pkl
    label_encoders.pkl
==========================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# ----------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# ----------------------------------------------------------------
# LOAD MODEL & PREPROCESSING OBJECTS (cached so it loads once)
# ----------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    with open("heart_disease_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("label_encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    return model, scaler, encoders

try:
    model, scaler, label_encoders = load_artifacts()
    artifacts_loaded = True
except FileNotFoundError:
    artifacts_loaded = False

# Column order must match training (X.columns order from training script)
FEATURE_ORDER = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                  'thalch', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

# ----------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------
st.sidebar.title("ℹ️ About")
st.sidebar.info(
    """
    This app predicts the likelihood of **heart disease**
    using a trained **Random Forest** model on the
    UCI Heart Disease dataset (920 patient records,
    4 medical centers).

    **Model performance:**
    - Accuracy: ~83%
    - ROC-AUC: ~92%
    """
)
st.sidebar.markdown("---")
st.sidebar.markdown("Built with **Streamlit + scikit-learn**")

# ----------------------------------------------------------------
# MAIN TITLE
# ----------------------------------------------------------------
st.title("❤️ Heart Disease Prediction System")
st.write("Enter the patient's clinical details below to predict heart disease risk.")

if not artifacts_loaded:
    st.error(
        "Model files not found! Please make sure `heart_disease_model.pkl`, "
        "`scaler.pkl`, and `label_encoders.pkl` are in the same folder as this app."
    )
    st.stop()

st.markdown("---")

# ----------------------------------------------------------------
# INPUT FORM
# ----------------------------------------------------------------
with st.form("patient_form"):
    st.subheader("🧾 Patient Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=50)
        sex = st.selectbox("Sex", ["Male", "Female"])
        cp = st.selectbox(
            "Chest Pain Type",
            ["typical angina", "atypical angina", "non-anginal", "asymptomatic"]
        )
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0, max_value=300, value=120)
        chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=0, max_value=700, value=200)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl?", ["True", "False"])
        restecg = st.selectbox(
            "Resting ECG Result",
            ["normal", "lv hypertrophy", "st-t abnormality"]
        )

    with col2:
        thalch = st.number_input("Max Heart Rate Achieved", min_value=0, max_value=250, value=150)
        exang = st.selectbox("Exercise Induced Angina?", ["True", "False"])
        oldpeak = st.number_input("ST Depression (oldpeak)", min_value=-5.0, max_value=10.0, value=1.0, step=0.1)
        slope = st.selectbox("Slope of Peak Exercise ST Segment", ["upsloping", "flat", "downsloping"])
        ca = st.number_input("Number of Major Vessels Colored (0-3)", min_value=0, max_value=3, value=0)
        thal = st.selectbox("Thalassemia", ["normal", "fixed defect", "reversable defect"])

    submitted = st.form_submit_button("🔍 Predict")

# ----------------------------------------------------------------
# PREDICTION LOGIC
# ----------------------------------------------------------------
if submitted:
    input_dict = {
        'age': age,
        'sex': sex,
        'cp': cp,
        'trestbps': trestbps,
        'chol': chol,
        'fbs': fbs == "True",
        'restecg': restecg,
        'thalch': thalch,
        'exang': exang == "True",
        'oldpeak': oldpeak,
        'slope': slope,
        'ca': ca,
        'thal': thal
    }

    input_df = pd.DataFrame([input_dict])

    # Encode categorical columns using the SAME encoders from training
    categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']
    try:
        for col in categorical_cols:
            le = label_encoders[col]
            input_df[col] = le.transform(input_df[col].astype(str))
    except ValueError as e:
        st.error(f"Encoding error: {e}. Check that input categories match training categories.")
        st.stop()

    # Reorder columns to match training order
    input_df = input_df[FEATURE_ORDER]

    # Scale features
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.markdown("---")
    st.subheader("📊 Prediction Result")

    col_a, col_b = st.columns(2)

    with col_a:
        if prediction == 1:
            st.error("⚠️ **Heart Disease Detected**")
        else:
            st.success("✅ **No Heart Disease Detected**")

    with col_b:
        st.metric("Probability of Disease", f"{probability * 100:.1f}%")

    # Probability bar chart
    fig, ax = plt.subplots(figsize=(5, 1.2))
    ax.barh(["Disease Risk"], [probability * 100], color="#e74c3c" if probability > 0.5 else "#27ae60")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probability (%)")
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    st.pyplot(fig)

    # Risk level message
    if probability >= 0.75:
        st.warning("🔴 **High Risk** — Strongly recommend consulting a cardiologist.")
    elif probability >= 0.5:
        st.warning("🟠 **Moderate Risk** — Medical check-up advised.")
    elif probability >= 0.25:
        st.info("🟡 **Low-Moderate Risk** — Monitor health regularly.")
    else:
        st.info("🟢 **Low Risk** — Maintain a healthy lifestyle.")

    with st.expander("📋 View input data sent to model"):
        st.dataframe(input_df)

    st.caption(
        "⚠️ Disclaimer: This tool is for educational/academic project purposes only "
        "and is NOT a substitute for professional medical diagnosis."
    )

st.markdown("---")
st.caption("Heart Disease Prediction | ML Model: Random Forest | Dataset: UCI Heart Disease (920 records)")