import os
import joblib
import numpy as np
import librosa
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import lightgbm as lgb
import xgboost as xgb

# --- CẤU HÌNH ---
MODEL_DIR = './ensemble/models'
DATA_DIR = './data/csv'
SCALER_PATH = os.path.join(DATA_DIR, 'scaler.joblib')

SAMPLE_RATE = 16000
TARGET_SECONDS = 9
NUM_SAMPLES = TARGET_SECONDS * SAMPLE_RATE
N_MFCC = 20
N_CHROMA = 12

LABEL_NAMES = [
    'Fan-Normal','Fan-Abnormal','Pump-Normal','Pump-Abnormal',
    'Slider-Normal','Slider-Abnormal','Valve-Normal','Valve-Abnormal'
]

# --- HÀM TRÍCH XUẤT FEATURES ---
def extract_features(audio):
    y = librosa.util.fix_length(audio, size=NUM_SAMPLES)
    mfcc = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    chroma = librosa.feature.chroma_stft(y=y, sr=SAMPLE_RATE, n_chroma=N_CHROMA)
    chroma_mean = np.mean(chroma, axis=1)
    chroma_std = np.std(chroma, axis=1)
    contrast = librosa.feature.spectral_contrast(y=y, sr=SAMPLE_RATE)
    contrast_mean = np.mean(contrast, axis=1)
    contrast_std = np.std(contrast, axis=1)
    spec_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=SAMPLE_RATE))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    return np.concatenate([
        mfcc_mean, mfcc_std,
        chroma_mean, chroma_std,
        contrast_mean, contrast_std,
        [spec_centroid, zcr]
    ])

# --- HÀM DỰ ĐOÁN 1 FILE ---
def predict_single_audio_file(file_path, models, scaler=None):
    audio_data = np.load(file_path)
    features = extract_features(audio_data).reshape(1, -1)
    if scaler:
        features = scaler.transform(features)

    predictions = {}
    for name, model in models.items():
        probs = model.predict_proba(features)[0]
        idx = np.argmax(probs)
        predictions[name] = (LABEL_NAMES[idx], probs[idx])
    # Soft voting ensemble
    avg_probs = sum([model.predict_proba(features)[0] for model in models.values()]) / len(models)
    ensemble_idx = np.argmax(avg_probs)
    predictions['Ensemble'] = (LABEL_NAMES[ensemble_idx], avg_probs[ensemble_idx])
    return predictions

# --- MAIN ---
if __name__ == '__main__':
    # Load scaler
    scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None

    # Load models
    models = {
        'SVM': joblib.load(os.path.join(MODEL_DIR, 'svm_model.pkl')),
        'LightGBM': joblib.load(os.path.join(MODEL_DIR, 'lgb_model.pkl')),
        'XGBoost': joblib.load(os.path.join(MODEL_DIR, 'xgb_model.pkl'))
    }

    # File NPY mẫu
    AUDIO_FILE = './data/npy/file_-6dB_npy/fan/id_00/abnormal/00000012.npy'
    preds = predict_single_audio_file(AUDIO_FILE, models, scaler)

    print(f"\n🎯 Kết quả dự đoán cho file: {os.path.basename(AUDIO_FILE)}")
    for model_name, (label, conf) in preds.items():
        print(f"{model_name:10s} -> {label:20s} | Confidence: {conf:.2%}")
