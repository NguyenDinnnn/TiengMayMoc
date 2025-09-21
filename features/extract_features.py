# file: features/extract_features.py
import numpy as np
import librosa

# --- CẤU HÌNH CHUNG ---
SAMPLE_RATE = 16000
TARGET_SECONDS = 9
NUM_SAMPLES = TARGET_SECONDS * SAMPLE_RATE
N_MFCC = 20
N_CHROMA = 12

def extract_features(audio: np.ndarray) -> np.ndarray:
    """
    Trích xuất đặc trưng từ audio.
    Bao gồm: MFCC (mean+std), Chroma (mean+std),
    Spectral Contrast (mean+std), Spectral Centroid, ZCR.
    """
    if not isinstance(audio, np.ndarray) or audio.size == 0 or np.all(audio == 0):
        # Nếu audio rỗng hoặc toàn zero, trả về vector zero
        return np.zeros(N_MFCC*2 + N_CHROMA*2 + 14)  # 14 = contrast_mean+contrast_std+spec_centroid+zcr

    # Fix chiều dài audio
    y = librosa.util.fix_length(audio, size=NUM_SAMPLES)

    # MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
    mfcc_mean, mfcc_std = np.mean(mfcc, axis=1), np.std(mfcc, axis=1)

    # Chroma
    chroma = librosa.feature.chroma_stft(y=y, sr=SAMPLE_RATE, n_chroma=N_CHROMA)
    chroma_mean, chroma_std = np.mean(chroma, axis=1), np.std(chroma, axis=1)

    # Spectral Contrast
    contrast = librosa.feature.spectral_contrast(y=y, sr=SAMPLE_RATE)
    contrast_mean, contrast_std = np.mean(contrast, axis=1), np.std(contrast, axis=1)

    # Spectral Centroid & ZCR
    spec_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=SAMPLE_RATE))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))

    # Kết hợp tất cả thành 1 vector
    features = np.concatenate([
        mfcc_mean, mfcc_std,
        chroma_mean, chroma_std,
        contrast_mean, contrast_std,
        [spec_centroid, zcr]
    ])
    return features
