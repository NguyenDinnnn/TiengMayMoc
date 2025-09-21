# file: utils/preprocessing.py
import os
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib

# Import hàm trích xuất đặc trưng từ features module
from features.extract_features import extract_features

# --- CẤU HÌNH NHÃN CHUNG ---
LABEL_MAP = {
    'fan_normal': 0, 'fan_abnormal': 1,
    'pump_normal': 2, 'pump_abnormal': 3,
    'slider_normal': 4, 'slider_abnormal': 5,
    'valve_normal': 6, 'valve_abnormal': 7
}

def get_label_from_path(path: str) -> int:
    """
    Lấy nhãn từ đường dẫn file npy.
    Ví dụ: /.../fan/normal/file.npy => 'fan_normal'
    """
    parts = os.path.normpath(path).split(os.sep)
    if len(parts) < 4:
        raise ValueError(f"Đường dẫn không đủ cấp: {path}")
    key = f"{parts[-4]}_{parts[-2]}"
    if key not in LABEL_MAP:
        raise ValueError(f"Nhãn không xác định: {key}")
    return LABEL_MAP[key]

def safe_apply_smote(X: np.ndarray, y: np.ndarray):
    """
    Áp dụng SMOTE an toàn: chỉ khi có ít nhất 2 lớp.
    """
    if len(np.unique(y)) < 2:
        print("⚠️ Không đủ lớp để áp dụng SMOTE. Bỏ qua SMOTE.")
        return X, y
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X, y)
    print(f"✅ SMOTE xong: {np.bincount(y_res)}")
    return X_res, y_res

def scale_data(X_train, X_test, save_path=None):
    """
    Chuẩn hóa dữ liệu (StandardScaler) và lưu scaler nếu cần.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    if save_path:
        joblib.dump(scaler, save_path)
    return X_train_scaled, X_test_scaled

def prepare_dataset_from_npy(npy_dir, output_dir, apply_smote=True, save_scaler_path=None):
    """
    Chuẩn bị dữ liệu train/test từ thư mục NPY:
    - Trích xuất đặc trưng
    - Chia train/test
    - SMOTE (tùy chọn)
    - Chuẩn hóa
    - Lưu CSV
    """
    os.makedirs(output_dir, exist_ok=True)
    npy_files = glob.glob(os.path.join(npy_dir, '**', '*.npy'), recursive=True)
    if not npy_files:
        raise FileNotFoundError(f"Không tìm thấy file .npy nào trong '{npy_dir}'")

    all_features, all_labels = [], []
    for npy_path in tqdm(npy_files, desc="📊 Trích xuất đặc trưng"):
        audio_data = np.load(npy_path)
        features = extract_features(audio_data)
        try:
            label = get_label_from_path(npy_path)
        except ValueError:
            continue
        all_features.append(features)
        all_labels.append(label)

    X = np.array(all_features)
    y = np.array(all_labels)

    # Chia train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # SMOTE
    if apply_smote:
        X_train, y_train = safe_apply_smote(X_train, y_train)

    # Chuẩn hóa
    X_train_scaled, X_test_scaled = scale_data(X_train, X_test, save_scaler_path)

    # Lưu CSV
    pd.DataFrame(np.hstack([X_train_scaled, y_train.reshape(-1, 1)])).to_csv(
        os.path.join(output_dir, 'train_data.csv'), index=False
    )
    pd.DataFrame(np.hstack([X_test_scaled, y_test.reshape(-1, 1)])).to_csv(
        os.path.join(output_dir, 'test_data.csv'), index=False
    )
    print(f"\n✅ Hoàn tất! Dữ liệu lưu tại '{output_dir}'")
    return X_train_scaled, X_test_scaled, y_train, y_test
