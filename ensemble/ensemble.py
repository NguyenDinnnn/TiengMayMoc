# file: ensemble/ensemble.py
import pandas as pd
import numpy as np
from sklearn.svm import SVC
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
import joblib
import os

def run_ensemble(train_csv, test_csv, scaler_path=None, save_models_dir='./ensemble/models'):
    """
    Train 3 model (SVM, LightGBM, XGBoost) và kết hợp bằng soft voting.
    Lưu model pickle vào save_models_dir.
    """
    # --- LOAD CSV ---
    train_df = pd.read_csv(train_csv)
    test_df  = pd.read_csv(test_csv)

    X_train = train_df.iloc[:, :-1].values
    y_train = train_df.iloc[:, -1].values.astype(int)
    X_test  = test_df.iloc[:, :-1].values
    y_test  = test_df.iloc[:, -1].values.astype(int)

    # --- LOAD SCALER nếu có ---
    if scaler_path and os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        X_train = scaler.transform(X_train)
        X_test  = scaler.transform(X_test)

    # --- KHỞI TẠO MÔ HÌNH ---
    svm_model = SVC(probability=True, kernel='rbf', C=10, gamma=0.01, random_state=42)
    lgb_model = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=42)
    xgb_model = xgb.XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6,
                                  use_label_encoder=False, eval_metric='mlogloss', random_state=42)

    # --- HUẤN LUYỆN ---
    print("🔹 Training SVM...")
    svm_model.fit(X_train, y_train)

    print("🔹 Training LightGBM...")
    lgb_model.fit(X_train, y_train)

    print("🔹 Training XGBoost...")
    xgb_model.fit(X_train, y_train)

    # --- DỰ ĐOÁN SOFT VOTING ---
    svm_probs = svm_model.predict_proba(X_test)
    lgb_probs = lgb_model.predict_proba(X_test)
    xgb_probs = xgb_model.predict_proba(X_test)

    avg_probs = (svm_probs + lgb_probs + xgb_probs) / 3
    y_pred = np.argmax(avg_probs, axis=1)
    classes = svm_model.classes_
    y_pred_labels = classes[y_pred]

    # --- ĐÁNH GIÁ ---
    print("\n📊 Classification Report (Ensemble Soft Voting):")
    print(classification_report(y_test, y_pred_labels))

    # --- LƯU MODEL ---
    os.makedirs(save_models_dir, exist_ok=True)
    joblib.dump(svm_model, os.path.join(save_models_dir, 'svm_model.pkl'))
    joblib.dump(lgb_model, os.path.join(save_models_dir, 'lgb_model.pkl'))
    joblib.dump(xgb_model, os.path.join(save_models_dir, 'xgb_model.pkl'))
    print(f"✅ Các model đã được lưu trong '{save_models_dir}'")
