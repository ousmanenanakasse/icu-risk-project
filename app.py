import joblib
import pandas as pd
from src.build_dataset import extract_features_from_df
import streamlit as st

st.set_page_config(page_title="ICU Multiorgan Risk Predictor", layout="wide")
st.title("ICU Sepsis, AKI & Multiorgan Failure Risk Predictor")

models = joblib.load("models/multiorgan_models.joblib")
uploaded = st.file_uploader("Upload Patient ICU Record (.psv)", type=["psv"])

if uploaded is not None:
  df = pd.read_csv(uploaded, sep="|")
  X_patient = pd.DataFrame([extract_features_from_df(df)])

  st.subheader("Predicted Risk Scores (Based on First 12 Hours)")
  c1, c2, c3 = st.columns(3)
  c1.metric(
      "Sepsis Risk", f"{models['y_sepsis'].predict_proba(X_patient)[0, 1]:.1%}"
  )
  c2.metric(
      "AKI Risk", f"{models['y_aki'].predict_proba(X_patient)[0, 1]:.1%}"
  )
  c3.metric(
      "Multiorgan Failure",
      f"{models['y_multiorgan'].predict_proba(X_patient)[0, 1]:.1%}",
  )

  st.subheader("Patient Vitals & Labs Trajectory")
  cols = [
      c
      for c in [
          "HR",
          "MAP",
          "O2Sat",
          "Temp",
          "Resp",
          "Creatinine",
          "Lactate",
          "Platelets",
      ]
      if c in df.columns
  ]
  st.dataframe(df[cols].head(12))