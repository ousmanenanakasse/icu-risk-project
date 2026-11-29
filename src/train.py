import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

df = pd.read_csv('data/icu_tabular_cohort.csv')
targets = ['y_sepsis', 'y_aki', 'y_multiorgan']
X = df.drop(columns=['patient_id'] + targets)

best_models = {}

for target in targets:
  print(f'\n================ {target.upper()} ================')
  y = df[target]
  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42, stratify=y
  )

  candidates = {
      'LogisticRegression': make_pipeline(
          SimpleImputer(strategy='median'),
          StandardScaler(),
          LogisticRegression(max_iter=1000, class_weight='balanced'),
      ),
      'XGBoost': xgb.XGBClassifier(
          n_estimators=200,
          learning_rate=0.05,
          max_depth=4,
          scale_pos_weight=(len(y_train) - y_train.sum()) / y_train.sum(),
          random_state=42,
          eval_metric='logloss',
      ),
      'LightGBM': lgb.LGBMClassifier(
          n_estimators=200,
          learning_rate=0.05,
          class_weight='balanced',
          random_state=42,
          verbose=-1,
      ),
  }

  for name, model in candidates.items():
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    auroc = roc_auc_score(y_test, probs)
    auprc = average_precision_score(y_test, probs)
    print(f'{name:20s} | AUROC: {auroc:.3f} | AUPRC: {auprc:.3f}')

    if name == 'LightGBM':
      best_models[target] = model

joblib.dump(best_models, 'models/multiorgan_models.joblib')
print('\nSaved LightGBM models to models/multiorgan_models.joblib')

explainer = shap.TreeExplainer(best_models['y_sepsis'])
shap_values = explainer.shap_values(X_test)
if isinstance(shap_values, list):
  shap_values = shap_values[1]

plt.figure()
shap.summary_plot(shap_values, X_test, show=False, max_display=12)
plt.tight_layout()
plt.savefig('models/shap_sepsis_summary.png', dpi=150)
print('Saved SHAP plot to models/shap_sepsis_summary.png')