import os
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, matthews_corrcoef,
    roc_auc_score, average_precision_score
)

# --- CẤU HÌNH ---
MODEL_DIR = './ensemble/models'
DATA_DIR  = './data/csv'
SCALER_PATH = os.path.join(DATA_DIR, 'scaler.joblib')

LABEL_NAMES = [
    'Fan-Normal','Fan-Abnormal','Pump-Normal','Pump-Abnormal',
    'Slider-Normal','Slider-Abnormal','Valve-Normal','Valve-Abnormal'
]

MACHINE_LABELS = {
    'fan':[0,1],
    'pump':[2,3],
    'slider':[4,5],
    'valve':[6,7]
}

# --- LOAD TEST DATA ---
test_csv = os.path.join(DATA_DIR, 'test_data.csv')
df_test = pd.read_csv(test_csv)
X_test = df_test.iloc[:, :-1].values
y_test = df_test.iloc[:, -1].values.astype(int)

# --- LOAD SCALER ---
if os.path.exists(SCALER_PATH):
    scaler = joblib.load(SCALER_PATH)
    X_test = scaler.transform(X_test)

# --- LOAD MODELS ---
models = {
    'SVM': joblib.load(os.path.join(MODEL_DIR, 'svm_model.pkl')),
    'LightGBM': joblib.load(os.path.join(MODEL_DIR, 'lgb_model.pkl')),
    'XGBoost': joblib.load(os.path.join(MODEL_DIR, 'xgb_model.pkl'))
}

# --- HÀM TÍNH METRICS ---
def compute_metrics(y_true, y_pred, y_probs):
    metrics = {}
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['f1'] = f1_score(y_true, y_pred, average='weighted')
    metrics['mcc'] = matthews_corrcoef(y_true, y_pred)
    try:
        metrics['auc_roc'] = roc_auc_score(pd.get_dummies(y_true), y_probs, average='weighted', multi_class='ovr')
        metrics['auc_pr'] = average_precision_score(pd.get_dummies(y_true), y_probs, average='weighted')
    except:
        metrics['auc_roc'] = None
        metrics['auc_pr'] = None
    return metrics

# --- ĐÁNH GIÁ TỪNG MODEL ---
results = {}
for name, model in models.items():
    y_pred = model.predict(X_test)
    y_probs = model.predict_proba(X_test)
    res = {}
    for machine, idxs in MACHINE_LABELS.items():
        mask = np.isin(y_test, idxs)
        res[machine] = compute_metrics(y_test[mask], y_pred[mask], y_probs[mask][:, idxs])
    res['total'] = compute_metrics(y_test, y_pred, y_probs)
    results[name] = res

# --- SOFT VOTING ENSEMBLE ---
avg_probs = sum([model.predict_proba(X_test) for model in models.values()])/len(models)
y_pred_ensemble = np.argmax(avg_probs, axis=1)
ensemble_res = {}
for machine, idxs in MACHINE_LABELS.items():
    mask = np.isin(y_test, idxs)
    ensemble_res[machine] = compute_metrics(y_test[mask], y_pred_ensemble[mask], avg_probs[mask][:, idxs])
ensemble_res['total'] = compute_metrics(y_test, y_pred_ensemble, avg_probs)
results['Ensemble'] = ensemble_res

# --- IN KẾT QUẢ ---
for model_name, metrics_dict in results.items():
    print(f"\n=== {model_name} ===")
    for machine, m in metrics_dict.items():
        print(f"\n{machine.upper()}:")
        for k,v in m.items():
            print(f"{k:8s}: {v if v is not None else 'NA'}")

# --- LƯU CSV ---
output_csv = './ensemble/evaluation_metrics.csv'
records = []
for model_name, metrics_dict in results.items():
    for machine, m in metrics_dict.items():
        row = {'model': model_name, 'machine': machine}
        row.update(m)
        records.append(row)
pd.DataFrame(records).to_csv(output_csv, index=False)
print(f"\n✅ Kết quả các chỉ số đánh giá đã lưu tại {output_csv}")
