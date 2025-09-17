# app_streamlit.py
"""
Minimal Streamlit demo for the Risk Assessment App (MVP).
Run: streamlit run app_streamlit.py
"""
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import shap
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="Risk Assessment System (Demo)", layout="centered")

import streamlit as st

# Centered Title
st.markdown("<h1 style='text-align: center;'>PSRAS.01</h1>", unsafe_allow_html=True)

# Centered Subheading
st.markdown(
    "<h3 style='text-align: center;'>Probation Services Risk Assessment System Version 01</h3>",
    unsafe_allow_html=True,
)
st.markdown(
    "<h5 style='text-align: center;'>A Predictive AI Application for Rehabilitation & Risk Assessment</h5>",
    unsafe_allow_html=True,
)

st.warning(
    "Advisory only. Final decisions must be made by qualified staff. THIS IS A SYNTHETIC DEMO."
)

# Load model pipeline (must have been created by train_model.py)
MODEL_PATH = "models/final_pipeline.joblib"
PREP_PATH = "models/preprocessor.joblib"
SHAP_EXPL_PATH = "models/shap_explainer.joblib"
THRESH_PATH = "models/threshold.json"

if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Run `python train_model.py` first.")
    st.stop()

pipe = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREP_PATH) if os.path.exists(PREP_PATH) else None

# Input form
with st.form("profile_form"):
    age = st.number_input("Age", min_value=18, max_value=80, value=30)
    gender = st.selectbox("Gender", ["male", "female", "nonbinary"])
    ethnicity = st.selectbox(
        "Ethnicity", ["white", "black", "south_asian", "mixed", "other"]
    )
    past_convictions_count = st.number_input(
        "Past convictions", min_value=0, max_value=20, value=0
    )
    most_serious_offence_type = st.selectbox(
        "Most serious offence",
        ["non-violent", "violent", "sexual", "drugs", "property"],
    )
    days_since_release = st.number_input(
        "Days since release", min_value=0, max_value=3650, value=200
    )
    compliance_rate = st.slider("Compliance rate (0-1)", 0.0, 1.0, 0.8)
    substance_abuse_flag = st.checkbox("Substance abuse flag", value=False)
    mental_health_flag = st.checkbox("Mental health flag", value=False)
    social_support_score = st.slider("Social support (0-100)", 0, 100, 60)
    housing_stability_score = st.slider("Housing stability (0-100)", 0, 100, 70)
    previous_rehab_programs = st.number_input(
        "Previous rehab programs", min_value=0, max_value=10, value=0
    )
    psychometric_risk_score = st.slider("Psychometric risk (0-100)", 0, 100, 50)
    education_level = st.selectbox(
        "Education level", ["none", "primary", "secondary", "vocational", "degree"]
    )
    employment_status = st.selectbox(
        "Employment status", ["employed", "unemployed", "student", "disabled", "other"]
    )

    submitted = st.form_submit_button("Predict")

if submitted:
    # Build dataframe for prediction (must match features used in training)
    input_df = pd.DataFrame(
        [
            {
                "age": age,
                "past_convictions_count": past_convictions_count,
                "days_since_release": days_since_release,
                "compliance_rate": compliance_rate,
                "social_support_score": social_support_score,
                "housing_stability_score": housing_stability_score,
                "previous_rehab_programs": previous_rehab_programs,
                "psychometric_risk_score": psychometric_risk_score,
                "gender": gender,
                "ethnicity": ethnicity,
                "most_serious_offence_type": most_serious_offence_type,
                "education_level": education_level,
                "employment_status": employment_status,
                "substance_abuse_flag": int(substance_abuse_flag),
                "mental_health_flag": int(mental_health_flag),
            }
        ]
    )

    # replicate training feature engineering
    bins = [-1, 30, 365, 365 * 3, 365 * 10]
    labels = ["<1m", "1m-1y", "1y-3y", "3y+"]
    input_df["release_recency_bucket"] = pd.cut(
        input_df["days_since_release"], bins=bins, labels=labels
    )
    input_df["high_past_convictions"] = (
        input_df["past_convictions_count"] >= 3
    ).astype(int)
    input_df["age_x_compliance"] = input_df["age"] * input_df["compliance_rate"]

    # Predict
    prob = pipe.predict_proba(input_df)[0, 1]
    st.metric("Predicted probability (reoffend in 12 months)", f"{prob:.6f}")

    # Binary decision with threshold
    default_thresh = 0.5
    if os.path.exists(THRESH_PATH):
        try:
            import json as _json

            with open(THRESH_PATH, "r") as f:
                default_thresh = float(_json.load(f).get("threshold", 0.5))
        except Exception:
            pass
    threshold = st.slider("Decision threshold", 0.0, 1.0, float(default_thresh), 0.01)
    decision = "HIGH RISK" if prob >= threshold else "LOW RISK"
    st.write(f"Decision (threshold={threshold:.2f}): **{decision}**")

    # Local SHAP explanation (try to compute if model is tree-type)
    try:
        explainer = None
        if os.path.exists(SHAP_EXPL_PATH):
            explainer = joblib.load(SHAP_EXPL_PATH)
        else:
            # compute small explainer on-the-fly (may take a few seconds)
            native_clf = pipe.named_steps["clf"]
            explainer = shap.TreeExplainer(native_clf)

        # Need preprocessed array
        pre = pipe.named_steps["preprocessor"]
        X_trans = pre.transform(input_df)
        shap_values = explainer.shap_values(X_trans)

        # Select positive-class index if available
        pos_idx = 1
        try:
            classes = pipe.named_steps["clf"].classes_
            if isinstance(classes, (list, np.ndarray)):
                if 1 in list(classes):
                    pos_idx = int(list(classes).index(1))
                else:
                    # fallback to last class
                    pos_idx = len(classes) - 1
        except Exception:
            pass

        # Expected value can be scalar or array (per-class)
        expected = explainer.expected_value
        base_value: float

        # SHAP return types vary by version: list, np.ndarray, or shap.Explanation
        if isinstance(shap_values, list):
            # Per-class list; select positive class, first (only) sample
            sv = shap_values[pos_idx]
            # Some versions return 2D; index the first sample
            sv = sv[0] if getattr(sv, "ndim", 2) == 2 else sv
            # choose per-class expected value
            if isinstance(expected, (list, np.ndarray)):
                base_value = float(np.array(expected)[pos_idx])
            else:
                base_value = float(expected)
        elif hasattr(shap_values, "values"):
            # shap.Explanation path
            sv_all = getattr(shap_values, "values")
            base_all = getattr(shap_values, "base_values", expected)
            # take first (only) sample
            sv = np.array(sv_all)
            if sv.ndim == 2:
                sv = sv[0]
            elif sv.ndim > 2:
                sv = sv.reshape(sv.shape[0], -1)[0]
            # base value selection
            ba = np.array(base_all)
            base_value = float(ba.reshape(-1)[0])
        else:
            # numpy array path
            sv = np.array(shap_values)
            # first sample
            if sv.ndim == 2:
                sv = sv[0]
            elif sv.ndim > 2:
                sv = sv.reshape(sv.shape[0], -1)[0]
            # expected value selection
            if isinstance(expected, (list, np.ndarray)):
                base_value = float(np.array(expected)[pos_idx])
            else:
                base_value = float(expected)

        # If sv is sparse or still 2D (1 x n), squeeze to 1D
        if hasattr(sv, "toarray"):
            sv = sv.toarray()
        sv = np.array(sv)
        if sv.ndim == 2 and min(sv.shape) == 1:
            sv = sv.squeeze()
        if sv.ndim != 1:
            # as a final fallback, take first row
            sv = (
                sv.ravel()
                if sv.size == sv.shape[-1]
                else sv.reshape(-1)[: sv.shape[-1]]
            )

        st.subheader("Local SHAP explanation (top contributors)")
        fig = plt.figure(figsize=(6, 4))
        shap.plots._waterfall.waterfall_legacy(
            base_value, sv, feature_names=None, show=False
        )
        st.pyplot(fig)
    except Exception as e:
        st.write("SHAP explanation not available:", e)
