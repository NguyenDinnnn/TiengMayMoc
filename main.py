# file: main.py
from utils.preprocessing import prepare_dataset_from_npy
from ensemble.ensemble import run_ensemble  # mình sẽ viết sẵn hàm run_ensemble trong ensemble.py

if __name__ == "__main__":
    # 1️⃣ Chuẩn bị dữ liệu
    X_train, X_test, y_train, y_test = prepare_dataset_from_npy(
        npy_dir='./data/npy/file_-6dB_npy',        # đường dẫn folder NPY
        output_dir='./data/csv',               # nơi lưu train/test CSV + scaler
        apply_smote=True,                            # có áp dụng SMOTE hay không
        save_scaler_path='./data/csv/scaler.joblib'
    )

    # 2️⃣ Train + ensemble soft voting
    run_ensemble(
        train_csv='./data/csv/train_data.csv',
        test_csv='./data/csv/test_data.csv',
        save_models_dir='./ensemble/models'
    )
