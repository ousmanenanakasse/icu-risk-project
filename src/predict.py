import sys
import joblib
import pandas as pd
from build_dataset import extract_features_from_df

if len(sys.argv) < 2:
    print("Usage: python src/predict.py <path_to_patient.psv>")
    sys.exit(1)

patient_file = sys.argv[1]
models = joblib.load("models/multiorgan_models.joblib")

df = pd.read_csv(patient_file, sep="|")
X_patient = pd.DataFrame([extract_features_from_df(df)])

print(f"\n=== ICU Risk Assessment: {patient_file} ===")
for target, model in models.items():
    prob = model.predict_proba(X_patient)[0, 1] * 100
    status = "HIGH RISK" if prob >= 50 else "LOW RISK"
    print(f"{target:15s} : {prob:5.1f}%  [{status}]")
