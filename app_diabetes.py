# app_diabetes.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Diabetes Risk Predictor", layout="centered")
st.title("🩺 Diabetes Risk Predictor (Pima dataset)")

ART = joblib.load("diabetes_model.pkl")
MODEL = ART["model"]
FEATURES = ART["feature_names"]

with st.sidebar:
    st.header("How to use")
    st.write("1) Put the CSV in this folder")
    st.write("2) Run: `python train_diabetes.py`")
    st.write("3) Run: `streamlit run app_diabetes.py`")

tab1, tab2 = st.tabs(["🧪 Prediction Form", "📊 Dataset Snapshot"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        Pregnancies = st.number_input("Pregnancies", 0, 20, 2)
        Glucose = st.number_input("Glucose (mg/dL)", 0, 250, 120)
        BloodPressure = st.number_input("BloodPressure (mm Hg)", 0, 140, 70)
        SkinThickness = st.number_input("SkinThickness (mm)", 0, 99, 20)
    with col2:
        Insulin = st.number_input("Insulin (mu U/ml)", 0, 900, 79)
        BMI = st.number_input("BMI", 0.0, 70.0, 32.0, step=0.1)
        DiabetesPedigreeFunction = st.number_input("DiabetesPedigreeFunction", 0.0, 3.0, 0.47, step=0.01)
        Age = st.number_input("Age", 21, 90, 33)

    if st.button("Predict"):
        X = pd.DataFrame([{
            "Pregnancies": Pregnancies,
            "Glucose": Glucose,
            "BloodPressure": BloodPressure,
            "SkinThickness": SkinThickness,
            "Insulin": Insulin,
            "BMI": BMI,
            "DiabetesPedigreeFunction": DiabetesPedigreeFunction,
            "Age": Age
        }])[FEATURES]  # keep column order

        prob = float(MODEL.predict_proba(X)[:,1])
        label = "Diabetic" if prob >= 0.5 else "Non-diabetic"
        st.success(f"Predicted probability: **{prob:.3f}**  →  **{label}**")

        # simple coefficient-based influence (LR only)
        try:
            coef = MODEL.named_steps["lr"].coef_[0]
            inf = pd.DataFrame({"feature": FEATURES, "abs_coef": np.abs(coef)}).sort_values("abs_coef", ascending=False)
            st.subheader("Feature influence (absolute coefficients)")
            st.bar_chart(inf.set_index("feature"))
        except Exception:
            pass

with tab2:
    st.caption("Pima Indians Diabetes (768 rows). If you place the CSV here as 'pima-indians-diabetes.csv', we’ll preview it.")
    try:
        df = pd.read_csv("diabetes.csv")
        st.dataframe(df.head(20), use_container_width=True)
        st.write("Class balance (Outcome):")
        st.bar_chart(df["Outcome"].value_counts())
    except Exception as e:
        st.info("CSV not found yet. Put 'pima-indians-diabetes.csv' next to this app.")
