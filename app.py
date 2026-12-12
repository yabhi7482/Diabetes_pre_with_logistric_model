import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load("logistric.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler


model, scaler = load_artifacts()

# Same column order as training (after get_dummies with drop_first=True)
FEATURE_COLUMNS = [
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
    "gender_Male",
    "gender_Other",
    "smoking_history_current",
    "smoking_history_ever",
    "smoking_history_former",
    "smoking_history_never",
    "smoking_history_not current",
]

st.title("🩺 Diabetes Prediction")
st.write("Enter the patient's health details and the model will estimate the risk of diabetes.")

with st.form("patient_form"):
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male", "Other"])
        age = st.number_input("Age", min_value=1, max_value=120, value=40, step=1)
        bmi = st.number_input("BMI", min_value=10.0, max_value=100.0, value=25.0, step=0.1)
        smoking = st.selectbox(
            "Smoking history",
            ["No Info", "never", "former", "current", "not current", "ever"],
        )

    with col2:
        hypertension = st.radio("Hypertension", ["No", "Yes"], horizontal=True)
        heart_disease = st.radio("Heart disease", ["No", "Yes"], horizontal=True)
        hba1c = st.number_input("HbA1c level", min_value=3.0, max_value=15.0, value=5.5, step=0.1)
        glucose = st.number_input(
            "Blood glucose level (mg/dL)", min_value=50, max_value=400, value=120, step=1
        )

    submitted = st.form_submit_button("Predict", use_container_width=True)


def build_input():
    row = {c: 0 for c in FEATURE_COLUMNS}
    # The notebook did df.astype(int), so bmi and HbA1c were truncated to int
    # before training. We do the same here so inputs match what the model saw.
    row["age"] = int(age)
    row["hypertension"] = 1 if hypertension == "Yes" else 0
    row["heart_disease"] = 1 if heart_disease == "Yes" else 0
    row["bmi"] = int(bmi)
    row["HbA1c_level"] = int(hba1c)
    row["blood_glucose_level"] = int(glucose)

    if gender == "Male":
        row["gender_Male"] = 1
    elif gender == "Other":
        row["gender_Other"] = 1

    # "No Info" is the dropped baseline category -> all zeros
    if smoking != "No Info":
        row[f"smoking_history_{smoking}"] = 1

    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


if submitted:
    X_new = build_input()
    X_scaled = scaler.transform(X_new)

    pred = model.predict(X_scaled)[0]
    prob = model.predict_proba(X_scaled)[0][1]

    st.divider()
    if pred == 1:
        st.error("⚠️ High risk: the model predicts **Diabetic**")
    else:
        st.success("✅ Low risk: the model predicts **Not Diabetic**")

    st.metric("Probability of diabetes", f"{prob * 100:.1f}%")
    st.progress(float(prob))

    with st.expander("Show input sent to model"):
        st.dataframe(X_new)

st.caption("This is a machine learning demo, not a medical diagnosis. Please consult a doctor.")