import glob
import os
import pandas as pd

VITALS = ['HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp']
LABS = [
    'BUN',
    'Creatinine',
    'Glucose',
    'Lactate',
    'Bilirubin_total',
    'WBC',
    'Platelets',
]


def extract_features_from_df(df):
  """Extracts first-12-hour summary features for one patient DataFrame."""
  window = df.iloc[:12].ffill()
  features = {
      'Age': df['Age'].iloc[0],
      'Gender': df['Gender'].iloc[0],
  }
  for col in VITALS + LABS:
    features[f'{col}_mean'] = window[col].mean()
    features[f'{col}_min'] = window[col].min()
    features[f'{col}_max'] = window[col].max()
    features[f'{col}_delta'] = window[col].iloc[-1] - window[col].iloc[0]
    features[f'{col}_measured'] = int(df[col].iloc[:12].notna().any())
  return features


def process_patient(filepath):
  df = pd.read_csv(filepath, sep='|')
  patient_id = os.path.basename(filepath).replace('.psv', '')

  if len(df) < 24:
    return None

  # Target 1: Sepsis (Sepsis-3 label)
  y_sepsis = int(df['SepsisLabel'].max() == 1)

  # Target 2: Acute Kidney Injury (KDIGO Creatinine criteria)
  creat = df['Creatinine'].ffill()
  baseline_creat = creat.min()
  y_aki = int(
      ((creat - baseline_creat) >= 0.3).any()
      or (creat >= 1.5 * baseline_creat).any()
  )

  # Target 3: Multiorgan Failure (>= 2 organ systems failing simultaneously)
  renal = (df['Creatinine'] >= 2.0).astype(int)
  liver = (df['Bilirubin_total'] >= 2.0).astype(int)
  coag = (df['Platelets'] < 100).astype(int)
  cardio = (df['MAP'] < 70).astype(int)
  resp = (df['O2Sat'] < 90).astype(int)
  y_multiorgan = int(((renal + liver + coag + cardio + resp) >= 2).any())

  row = {
      'patient_id': patient_id,
      'y_sepsis': y_sepsis,
      'y_aki': y_aki,
      'y_multiorgan': y_multiorgan,
  }
  row.update(extract_features_from_df(df))
  return row


if __name__ == '__main__':
  files = sorted(glob.glob('data/training_setA/*.psv'))
  print(f'Found {len(files)} patient files. Processing...')

  records = []
  for f in files[:10000]:
    res = process_patient(f)
    if res is not None:
      records.append(res)

  dataset = pd.DataFrame(records)
  dataset.to_csv('data/icu_tabular_cohort.csv', index=False)
  print(f'Saved {len(dataset)} patients to data/icu_tabular_cohort.csv')
  print('\nPositive Case Prevalence:')
  print(dataset[['y_sepsis', 'y_aki', 'y_multiorgan']].mean().round(3))