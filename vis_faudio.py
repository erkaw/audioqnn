import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from skimage.transform import resize

from preprocessing import TARGET_SHAPE

# ==========================================
# PENGATURAN PARAMETER
# ==========================================
TARGET_SR = 16000
DURATION = 4
N_MELS = 64
TARGET_SHAPE = (64, 64)  # Bentuk target untuk fitur spectrogram
# TODO: Ganti path ini dengan salah satu file audio asli di komputermu!
# Contoh: "data/UrbanSound8K/audio/fold1/70-4-0-0.wav"
AUDIO_PATH = "UrbanSound8K/audio/fold4/22883-7-35-3.wav" 

# Sistem otomatis membuat gelombang tiruan jika file belum diarahkan
if not os.path.exists(AUDIO_PATH):
    print("[-] File tidak ditemukan. Membuat sinyal tiruan untuk jalannya plot...")
    t = np.linspace(0, DURATION, TARGET_SR * DURATION)
    y = np.sin(2 * np.pi * 440 * t) + 0.4 * np.sin(2 * np.pi * 880 * t) + 0.2 * np.random.randn(len(t))
    sr = TARGET_SR
else:
    y, sr = librosa.load(AUDIO_PATH, sr=TARGET_SR, duration=DURATION)

# ==========================================
# 1. FUNGSI PREPROCESSING ASLI MILIKMU
# ==========================================
def load_and_preprocess_audio_user(file_path, sr=TARGET_SR, duration=DURATION):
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

# ==========================================
# 2. PROSES EKSTRAKSI STEP-BY-STEP UNTUK PLOT
# ==========================================
# Kita jalankan fungsi preprocessing kamu
y_processed, sr = load_and_preprocess_audio_user(AUDIO_PATH) if os.path.exists(AUDIO_PATH) else (y, TARGET_SR)

# Set nilai n_fft dan hop_length persis seperti logika di kodemu
n_fft = min(2048, len(y_processed))
hop_length = max(64, n_fft // 4)

# PANEL A: Sinyal Audio (y_processed)

# PANEL B: Spektrogram Linear (STFT)
stft = np.abs(librosa.stft(y_processed, n_fft=n_fft, hop_length=hop_length))

# PANEL C: Mel-Spektrogram (Skala Linear)
mel_spec = librosa.feature.melspectrogram(
    y=y_processed, sr=sr, n_mels=N_MELS, n_fft=n_fft, hop_length=hop_length
)

# PANEL D: Log-Mel Spectrogram (Skala dB)
log_mel = librosa.power_to_db(mel_spec, ref=np.max)

# PANEL E: Normalisasi & Resizing Sesuai Fungsi extract_logmel_features Kamu
log_mel_min = np.min(log_mel)
log_mel_max = np.max(log_mel)
log_mel_norm = (log_mel - log_mel_min) / (log_mel_max - log_mel_min + 1e-8)

resized_log_mel = resize(
    log_mel_norm, 
    TARGET_SHAPE, 
    anti_aliasing=True, 
    mode='reflect'
)

# ==========================================
# 3. PROSES PLOTTING PANORAMIC (1 BARIS, 5 KOLOM)
# ==========================================
fig, axes = plt.subplots(1, 5, figsize=(24, 4.5), dpi=300)

# --- PANEL 1: Sinyal Audio ---
librosa.display.waveshow(y_processed, sr=sr, ax=axes[0], color="#1f77b4")
axes[0].set_xlabel("Waktu (detik)", fontsize=10)
axes[0].set_ylabel("Amplitudo", fontsize=10)
axes[0].set_xlim(0, DURATION)
axes[0].grid(True, linestyle="--", alpha=0.4)

# --- PANEL 2: Spektrogram Linear (STFT) ---
img1 = librosa.display.specshow(librosa.amplitude_to_db(stft, ref=np.max), 
                                sr=sr, hop_length=hop_length, x_axis='time', y_axis='linear', ax=axes[1], cmap='magma')
fig.colorbar(img1, ax=axes[1], format='%+2.0f dB')
axes[1].set_xlabel("Waktu (detik)", fontsize=10)
axes[1].set_ylabel("Frekuensi (Hz)", fontsize=10)

# --- PANEL 3: Mel-Spektrogram ---
img2 = librosa.display.specshow(mel_spec, sr=sr, hop_length=hop_length, x_axis='time', y_axis='mel', ax=axes[2], cmap='magma')
fig.colorbar(img2, ax=axes[2])
axes[2].set_xlabel("Waktu (detik)", fontsize=10)
axes[2].set_ylabel("Frekuensi (Mel)", fontsize=10)

# --- PANEL 4: Log-Mel Spectrogram ---
img3 = librosa.display.specshow(log_mel, sr=sr, hop_length=hop_length, x_axis='time', y_axis='mel', ax=axes[3], cmap='magma')
fig.colorbar(img3, ax=axes[3], format='%+2.0f dB')
axes[3].set_xlabel("Waktu (detik)", fontsize=10)
axes[3].set_ylabel("Frekuensi (Mel)", fontsize=10)

# --- PANEL 5: Matriks Normalisasi & Resized 64x64 ---
img4 = axes[4].imshow(resized_log_mel, origin='lower', cmap='magma', aspect='auto')
fig.colorbar(img4, ax=axes[4])
axes[4].set_xlabel("Indeks Kolom (Waktu)", fontsize=10)
axes[4].set_ylabel("Indeks Baris (Frekuensi)", fontsize=10)

plt.tight_layout()

# Simpan gambar bersih tanpa judul
output_path = "results/audio_features.png"
plt.savefig(output_path, bbox_inches='tight', dpi=300)

print(f"[✓] Gambar plot yang 100% cocok dengan fungsi kodemu disimpan di: '{output_path}'")