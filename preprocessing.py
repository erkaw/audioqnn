# preprocessing.py
import os
import librosa
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from collections import defaultdict
from skimage.transform import resize

# Konfigurasi Utama
TARGET_SR = 16000
DURATION = 5.0      # Dipaksa tepat 5 detik untuk keselarasan inferensi
TARGET_COLS = 64    # Jumlah kolom (waktu) yang diinginkan
N_MFCC = 40         # Jumlah koefisien MFCC yang diminta
N_MELS = 128        # Jumlah filter Mel untuk log-mel spectrogram
TARGET_SHAPE = (64, 64) # Bentuk target untuk fitur spectrogram

URBAN_META = "UrbanSound8K/metadata/UrbanSound8K.csv"
URBAN_AUDIO = "UrbanSound8K/audio"

SELECTED_CLASSES = [
    "air_conditioner",
    "drilling",
    "engine_idling",
    "jackhammer",
    "siren",
]

CLASS_NAMES = {
    0: "air_conditioner",
    1: "drilling",
    2: "engine_idling",
    3: "jackhammer",
    4: "siren",
}

CLASS_TO_LABEL = {class_name: idx for idx, class_name in CLASS_NAMES.items()}

def load_and_preprocess_audio(file_path, sr=TARGET_SR, duration=DURATION):
    try:
        y, sr = librosa.load(file_path, sr=sr, duration=duration)
        y_trimmed, _ = librosa.effects.trim(y, top_db=30)
        if len(y_trimmed) == 0:
            y_trimmed = y

        target_len = int(sr * duration)
        
        if len(y_trimmed) < target_len:
            pad_len = target_len - len(y_trimmed)
            y_out = np.pad(y_trimmed, (0, pad_len), mode="wrap")  # Circular/Loop padding
        else:
            y_out = y_trimmed[:target_len]
            
        return y_out, sr
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, sr

# Extract MFCC features
def extract_mfcc_features(y, sr=TARGET_SR, n_mfcc=N_MFCC, target_cols=TARGET_COLS):
    if y is None or len(y) == 0:
        return None

    n_fft = min(2048, len(y))
    hop_length = max(64, n_fft // 4)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    
    # Normalisasi dimensi kolom (waktu) ke target_cols (64)
    if mfcc.shape[1] < target_cols:
        pad_width = target_cols - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode="constant", constant_values=0.0)
    else:
        mfcc = mfcc[:, :target_cols]
        
    # Min-max normalization agar fitur stabil pada range [0, 1]
    mfcc_min = np.min(mfcc)
    mfcc_max = np.max(mfcc)
    mfcc_norm = (mfcc - mfcc_min) / (mfcc_max - mfcc_min + 1e-8)
    
    return mfcc_norm

# Extract Log-Mel Spectrogram features
def extract_logmel_features(y, sr=TARGET_SR, n_mels=N_MELS, target_shape=TARGET_SHAPE):
    """
    Mengekstrak Log-Mel Spectrogram, lalu me-resize dimensinya 
    menggunakan metode rata-rata (anti-aliasing) menjadi tepat 64x64.
    """
    if y is None or len(y) == 0:
        return None

    n_fft = min(2048, len(y))
    hop_length = max(64, n_fft // 4)
    
    # 1. Ekstraksi Mel Spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length
    )
    
    # 2. Log-Scale (Desibel)
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)
    
    # 3. Normalisasi Min-Max [0, 1]
    log_mel_min = np.min(log_mel)
    log_mel_max = np.max(log_mel)
    log_mel_norm = (log_mel - log_mel_min) / (log_mel_max - log_mel_min + 1e-8)
    
    # 4. Averaging Resize ke 64x64
    resized_log_mel = resize(
        log_mel_norm, 
        target_shape, 
        anti_aliasing=True, 
        mode='reflect'
    )
    
    return resized_log_mel

# Dataset PyTorch untuk memuat audio dan labelnya, mengekstrak fitur MFCC
class dataset_audio(Dataset):
    def __init__(self, file_paths, labels):
        self.file_paths = file_paths
        self.labels = labels
        self.features = []

        for file_path in tqdm(file_paths, desc="Extracting 64x64 Log-Mel Features", leave=False):
            y, sr = load_and_preprocess_audio(file_path, sr=TARGET_SR)
            if y is not None:
                feat_2d = extract_logmel_features(y, sr=sr)
                self.features.append(feat_2d if feat_2d is not None else np.zeros(TARGET_SHAPE))
            else:
                self.features.append(np.zeros(TARGET_SHAPE))

        self.features = np.array(self.features)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        # Tensor output berukuran [1, 64, 64]
        feature_tensor = torch.tensor(self.features[idx], dtype=torch.float32).unsqueeze(0)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return feature_tensor, label

def load_urbansound8k_data(max_samples=None):
    if not os.path.exists(URBAN_META):
        raise FileNotFoundError(f"Metadata file tidak ditemukan di {URBAN_META}")

    df = pd.read_csv(URBAN_META)
    file_paths, labels = [], []
    report_tracker = {class_name: defaultdict(int) for class_name in SELECTED_CLASSES}
    raw_class_counts = defaultdict(int)

    for _, row in df.iterrows():
        raw_class = row["class"]
        raw_class_counts[raw_class] += 1
        if raw_class not in CLASS_TO_LABEL:
            continue

        file_path = os.path.join(URBAN_AUDIO, f"fold{int(row['fold'])}", row["slice_file_name"])
        if os.path.exists(file_path):
            file_paths.append(file_path)
            labels.append(CLASS_TO_LABEL[raw_class])
            report_tracker[raw_class][raw_class] += 1
            if max_samples and len(labels) >= max_samples:
                break

    return file_paths, labels, report_tracker, raw_class_counts

def balance_dataset_by_class(file_paths, labels, seed=42):
    class_to_items = defaultdict(list)
    for file_path, label in zip(file_paths, labels):
        class_to_items[int(label)].append(file_path)

    if not class_to_items:
        return [], []

    min_count = min(len(items) for items in class_to_items.values())
    rng = np.random.default_rng(seed)

    balanced_files = []
    balanced_labels = []
    for label in sorted(class_to_items):
        items = class_to_items[label]
        if len(items) > min_count:
            selected_idx = rng.choice(len(items), size=min_count, replace=False)
            selected_files = [items[idx] for idx in selected_idx]
        else:
            selected_files = list(items)
        balanced_files.extend(selected_files)
        balanced_labels.extend([label] * len(selected_files))

    combined = list(zip(balanced_files, balanced_labels))
    rng.shuffle(combined)
    if combined:
        balanced_files, balanced_labels = map(list, zip(*combined))
    else:
        balanced_files, balanced_labels = [], []

    return balanced_files, balanced_labels

def print_class_distribution(title, labels):
    counts = np.bincount(np.array(labels, dtype=int), minlength=len(CLASS_NAMES))
    print(title)
    for class_idx, count in enumerate(counts):
        print(f"  - {CLASS_NAMES[class_idx]:<15}: {count} audio")