import warnings
import argparse
import csv
import importlib
import os
import queue
import time
from datetime import datetime
from pathlib import Path
from collections import deque

import librosa  
import numpy as np
import torch
import torch.nn as nn
from skimage.transform import resize

import sounddevice as sd
try:
    from RPLCD.i2c import CharLCD
except ImportError:
    CharLCD = None

# Batasi utas komputasi lokal pada Raspberry Pi
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

torch.manual_seed(42)
np.random.seed(42)

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Definisikan PATH berkas bobot kedua model secara eksplisit
CNN_MODEL_PATH = RESULTS_DIR / "cnn_model.pth"
QNN_MODEL_PATH = RESULTS_DIR / "qnn_model.pth"
CSV_PATH = RESULTS_DIR / "inference_results.csv"

# ==========================================
# KONFIGURASI UTAMA SINKRON KODE TRAINING
# ==========================================
TARGET_SR = 16000
DURATION = 5.0          # Wajib 5.0 detik sesuai kode training
N_MELS = 128            # 128 filter mel sesuai kode training
TARGET_SHAPE = (64, 64) # Resolusi akhir matriks 2D
N_QUBITS = 6
Q_DEPTH = 4

HW_SAMPLE_RATE = 48000
BLOCK_SIZE = int(HW_SAMPLE_RATE * 1.0) # Pembacaan mic per 1 detik
AUDIO_CHANNELS = 2
LEFT_CHANNEL_INDEX = 0

DB_OFFSET = 93.5        # Faktor kalibrasi dBA mikrofon
NOISE_FLOOR = 0.0001

LCD_ADDRESS = 0x27
LCD_COLS = 20
LCD_ROWS = 4
lcd = None

CLASS_NAMES = {0: "air_con", 1: "drill", 2: "eng_idle", 3: "jackham", 4: "siren"}

# Aturan K3 dievaluasi berdasarkan output dari QNN
CLASS_RULES = {
    "air_con":   {"cat": "Machi", "NAB": 85.0, "WARNING": 80.0},  # Permenaker 5/2018
    "drill":     {"cat": "Machi", "NAB": 85.0, "WARNING": 80.0},  # Permenaker 5/2018
    "eng_idle":  {"cat": "Trspt", "NAB": 70.0, "WARNING": 55.0},  # KepmenLH 48/1996
    "jackham":   {"cat": "Machi", "NAB": 85.0, "WARNING": 80.0},  # Permenaker 5/2018
    "siren":     {"cat": "Indus", "NAB": 85.0, "WARNING": 80.0},  # Permenaker 5/2018
}

# Load simulator kuantum secara dinamis untuk inferensi lokal
import pennylane as qml
dev = qml.device("lightning.qubit", wires=N_QUBITS)

@qml.qnode(dev, interface="torch")
def variational_quantum_circuit(features, weights, wires):
    qml.AmplitudeEmbedding(features, wires=wires, pad_with=0.0, normalize=True)
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

# ==========================================
# DEFINISI ARSITEKTUR MODEL (SINKRON TRAINING)
# ==========================================
class CNN(nn.Module):
    def __init__(self, n_classes):
        super(CNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

class QNN(nn.Module):
    def __init__(self, n_classes, n_qubits, q_depth):
        super(QNN, self).__init__()
        self.n_qubits = n_qubits
        self.q_depth = q_depth
        self.classical_prep = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.fc_bridge = nn.Linear(512, 64)
        self.q_weights = nn.Parameter(torch.randn(q_depth, n_qubits, 3))
        self.post_linear = nn.Linear(n_qubits, n_classes)
    
    def forward(self, x):
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = self.classical_prep(x)
        x = x.view(x.size(0), -1)
        x = self.fc_bridge(x)
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        
        q_outputs = []
        for sample in x:
            sample_clean = torch.nan_to_num(sample, nan=0.0, posinf=0.0, neginf=0.0)
            norm = torch.norm(sample_clean, p=2)
            norm_val = norm.item()
            if np.isnan(norm_val) or np.isinf(norm_val) or norm_val <= 1e-8:
                sample_norm = torch.ones_like(sample_clean) / 8.0
            else:
                sample_norm = sample_clean / norm_val
            
            sample_cpu = sample_norm.to("cpu")
            weights_cpu = self.q_weights.to("cpu")
            q_out = variational_quantum_circuit(sample_cpu, weights_cpu, wires=range(self.n_qubits))
            q_out_tensor = torch.stack(q_out).to(self.fc_bridge.weight.device)
            q_outputs.append(q_out_tensor)
            
        q_features = torch.stack(q_outputs)
        logits = self.post_linear(q_features)
        return logits

# ==========================================
# UTALITAS PREPROCESSING AUDIO & FITUR
# ==========================================
def process_realtime_buffer_to_5s(y_16k, sr=TARGET_SR, duration=DURATION):
    y_trimmed, _ = librosa.effects.trim(y_16k, top_db=30)
    if len(y_trimmed) == 0:
        y_trimmed = y_16k

    target_len = int(sr * duration)
    if len(y_trimmed) < target_len:
        pad_len = target_len - len(y_trimmed)
        y_out = np.pad(y_trimmed, (0, pad_len), mode="wrap")
    else:
        y_out = y_trimmed[:target_len]
    return y_out

def extract_logmel_features_inference(y, sr=TARGET_SR, n_mels=N_MELS, target_shape=TARGET_SHAPE):
    if y is None or len(y) == 0:
        return None
    n_fft = min(2048, len(y))
    hop_length = max(64, n_fft // 4)
    
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length
    )
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)
    
    log_mel_min = np.min(log_mel)
    log_mel_max = np.max(log_mel)
    log_mel_norm = (log_mel - log_mel_min) / (log_mel_max - log_mel_min + 1e-8)
    
    resized_log_mel = resize(
        log_mel_norm, 
        target_shape, 
        anti_aliasing=True, 
        mode='reflect'
    )
    return resized_log_mel

# ==========================================
# ENGINE KALKULASI dBA, Leq, & REGULASI K3
# ==========================================
def calculate_instantaneous_dba(audio_data, sample_rate, db_offset):
    if len(audio_data) == 0: return 0.0
    stft = librosa.stft(audio_data)
    freqs = librosa.fft_frequencies(sr=sample_rate)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        a_weights_db = librosa.A_weighting(freqs)
    a_weights_linear = 10 ** (a_weights_db / 20.0)
    stft_weighted = np.abs(stft) * a_weights_linear[:, np.newaxis]
    power = np.mean(stft_weighted**2)
    return 10 * np.log10(power + 1e-10) + db_offset

def calculate_leq(dba_list):
    if not dba_list: return 0.0
    dba_array = np.array(dba_list)
    energi_suara = 10 ** (dba_array / 10.0)
    rata_rata_energi = np.mean(energi_suara)
    return 10 * np.log10(rata_rata_energi + 1e-10)

def calculate_max_exposure_time(leq_dba):
    if leq_dba <= 85.0:
        return ">8 Jam"
    if leq_dba >= 140.0:
        return "Tdk Papar"
    t_hours = 8.0 / (2.0 ** ((leq_dba - 85.0) / 3.0))
    if t_hours >= 1.0:
        return f"{t_hours:.2f} Jam"
    elif (t_hours * 60.0) >= 1.0:
        return f"{(t_hours * 60.0):.1f} Menit"
    else:
        return f"{(t_hours * 3600.0):.0f} Detik"

def evaluate_k3_status(qnn_pred_class, leq_dba):
    # Evaluasi status K3 murni bersumber dari kelas prediksi QNN
    rule = CLASS_RULES.get(qnn_pred_class, {"cat": "Indus", "NAB": 85.0, "WARNING": 80.0})
    category = rule["cat"]
    
    if leq_dba < rule["WARNING"]:
        status = "AMAN"
    elif leq_dba <= rule["NAB"]:
        status = "WASPADA"
    else:
        status = "BAHAYA"
        
    max_time = calculate_max_exposure_time(leq_dba)
    return category, status, max_time

# ==========================================
# INTERFACE LCD 2004A & PARSER LOG
# ==========================================
def init_lcd(enabled=True):
    global lcd
    if not enabled or CharLCD is None:
        lcd = None
        return
    try:
        lcd = CharLCD("PCF8574", LCD_ADDRESS, port=1, cols=LCD_COLS, rows=LCD_ROWS, dotsize=8)
        lcd.clear()
    except Exception as exc:
        print(f"LCD init failed: {exc}")
        lcd = None

def lcd_write(row, col, text):
    if lcd:
        lcd.cursor_pos = (row, col)
        lcd.write_string(text[:LCD_COLS].ljust(LCD_COLS))

def render_lcd_state(cnn_name, cnn_conf, qnn_name, qnn_conf, db_raw, dba, leq, max_time, category, status_k3, is_silence=False):
    if lcd is None: return

    if is_silence:
        lcd_write(0, 0, "C:--- --%|Q:--- --%")
        lcd_write(1, 0, f"R: {db_raw:5.1f} | A:  0.0")
        lcd_write(2, 0, f"L: {leq:5.1f} | >8 Jam")
        lcd_write(3, 0, f"{'SUNYI':<8} | AMAN")
        return

    # Penyeragaman panjang string nama (tetap 3 huruf awal)
    c_name = cnn_name[:3].ljust(3)
    q_name = qnn_name[:3].ljust(3)
    
    # KONDISI PINTAR: Hilangkan spasi pembatas jika nilai pembulatan menyentuh 100%
    c_space = "" if cnn_conf >= 99.5 else " "
    q_space = "" if qnn_conf >= 99.5 else " "

    # Pemotongan string indeks [:3] (contoh: "jackham" -> "jac") agar muat tepat 19-20 karakter
    line_0 = f"C:{c_name}{c_space}{cnn_conf:2.0f}%|Q:{q_name}{q_space}{qnn_conf:2.0f}%"
    line_1 = f"R: {db_raw:5.1f} | A: {dba:5.1f}"
    line_2 = f"L: {leq:5.1f} | {max_time}"
    line_3 = f"{category:<8} | {status_k3}"

    lcd_write(0, 0, line_0)
    lcd_write(1, 0, line_1)
    lcd_write(2, 0, line_2)
    lcd_write(3, 0, line_3)

def init_csv_writer(csv_path):
    csv_file = Path(csv_path)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_file.exists()
    handle = open(csv_file, "a", newline="", encoding="utf-8")
    writer = csv.writer(handle)
    if not file_exists:
        writer.writerow([
            "timestamp", "cnn_pred", "cnn_conf", "qnn_pred", "qnn_conf", 
            "category_qnn", "inst_dba", "leq_dba", "rms", "status_k3", "max_exposure_time"
        ])
        handle.flush()
    return handle, writer

# ==========================================
# MAIN EXECUTION ENGINE
# ==========================================
def parse_args():
    parser = argparse.ArgumentParser(description="Real-time Multi-Model Inference (CNN & QNN) UrbanSound8K")
    parser.add_argument("--csv", type=str, default=str(CSV_PATH), help="Path ke file CSV output")
    parser.add_argument("--device", type=int, default=None, help="ID index device hardware input audio")
    parser.add_argument("--no-lcd", action="store_true", help="Nonaktifkan driver layar I2C LCD")
    return parser.parse_args()

def main():
    args = parse_args()
    init_lcd(not args.no_lcd)
    
    n_classes = len(CLASS_NAMES)
    
    # Inisialisasi KEDUA model sekaligus
    print("[*] Menginisialisasi arsitektur CNN dan QNN...")
    cnn_model = CNN(n_classes=n_classes)
    qnn_model = QNN(n_classes=n_classes, n_qubits=N_QUBITS, q_depth=Q_DEPTH)

    # Memuat berkas bobot untuk masing-masing model
    print(f"[*] Memuat bobot CNN dari: {CNN_MODEL_PATH}")
    print(f"[*] Memuat bobot QNN dari: {QNN_MODEL_PATH}")
    
    try:
        cnn_model.load_state_dict(torch.load(CNN_MODEL_PATH, map_location="cpu"))
        qnn_model.load_state_dict(torch.load(QNN_MODEL_PATH, map_location="cpu"))
        cnn_model.eval()
        qnn_model.eval()
    except Exception as e:
        print(f"[-] Gagal memuat salah satu file checkpoint pth: {e}")
        if lcd: lcd_write(1, 0, "LOAD MODEL ERROR")
        return

    csv_handle, csv_writer = init_csv_writer(args.csv)
    audio_queue = queue.Queue()
    dba_history = deque(maxlen=600)
    
    def audio_callback(indata, frames, time_info, status):
        left_channel = indata[:, LEFT_CHANNEL_INDEX].copy()
        audio_queue.put(left_channel)

    print("[*] Mengaktifkan pemantauan paralel mikrofon RPi...")
    if lcd:
        lcd.clear()
        lcd_write(1, 0, "Listening...".center(LCD_COLS))

    try:
        with sd.InputStream(device=args.device, channels=AUDIO_CHANNELS, 
                            samplerate=HW_SAMPLE_RATE, blocksize=BLOCK_SIZE, 
                            callback=audio_callback):
            while True:
                audio_window = audio_queue.get() 
                start_time = time.time()
                
                # 1. Normalisasi sinyal mikrofon
                centered_48k = audio_window - np.mean(audio_window)
                rms = float(np.sqrt(np.mean(centered_48k ** 2)))
                
                # 2. Hitung tingkat tekanan desibel
                db_raw = 20.0 * np.log10(max(rms, 1e-12)) + DB_OFFSET
                inst_dba = calculate_instantaneous_dba(centered_48k, HW_SAMPLE_RATE, DB_OFFSET)
                
                if rms < NOISE_FLOOR:
                    dba_history.append(0.0)
                    leq_dba = calculate_leq(list(dba_history))
                    render_lcd_state("--", 0.0, "--", 0.0, db_raw, 0.0, leq_dba, ">8 Jam", "SUNYI", "AMAN", is_silence=True)
                    print(f"[{time.strftime('%H:%M:%S')}] SUNYI (DI BAWAH NOISE FLOOR)")
                    continue

                dba_history.append(inst_dba)
                leq_dba = calculate_leq(list(dba_history))

                # 3. Preprocessing audio (Resample ke 16kHz & Padding 5 detik)
                audio_16k = centered_48k[::3]
                audio_5s = process_realtime_buffer_to_5s(audio_16k, sr=TARGET_SR, duration=DURATION)
                
                # 4. Ekstraksi matriks Log-Mel Spectrogram 64x64
                features = extract_logmel_features_inference(audio_5s, sr=TARGET_SR)
                if features is None: continue
                
                feature_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                
                # 5. Eksekusi Paralel Kedua Model (Tanpa Gradien Pembelajaran)
                with torch.no_grad():
                    # Inferensi CNN
                    cnn_logits = cnn_model(feature_tensor)
                    cnn_probs = torch.softmax(cnn_logits, dim=1)[0].numpy()
                    cnn_idx = int(np.argmax(cnn_probs))
                    cnn_conf = float(cnn_probs[cnn_idx] * 100.0)
                    cnn_pred = CLASS_NAMES.get(cnn_idx, "Unknown")
                    
                    # Inferensi QNN
                    qnn_logits = qnn_model(feature_tensor)
                    qnn_probs = torch.softmax(qnn_logits, dim=1)[0].numpy()
                    qnn_idx = int(np.argmax(qnn_probs))
                    qnn_conf = float(qnn_probs[qnn_idx] * 100.0)
                    qnn_pred = CLASS_NAMES.get(qnn_idx, "Unknown")
                
                # 6. Evaluasi Ambang Batas Kebisingan Bersumber dari Prediksi Model QNN
                category_class, status_k3, max_time = evaluate_k3_status(qnn_pred, leq_dba)
                
                # 7. Render data ke layar LCD Fisik RPi secara simultan
                render_lcd_state(
                    cnn_name=cnn_pred, cnn_conf=cnn_conf,
                    qnn_name=qnn_pred, qnn_conf=qnn_conf,
                    db_raw=db_raw, dba=inst_dba, leq=leq_dba,
                    max_time=max_time, category=category_class, status_k3=status_k3
                )
                
                # Print log ringkas di terminal perangkat
                print(f"[{time.strftime('%H:%M:%S')}] C:{cnn_pred[:4]} ({cnn_conf:.0f}%) | Q:{qnn_pred[:4]} ({qnn_conf:.0f}%) | Leq:{leq_dba:.1f} dBA | Cat:{category_class} | K3:{status_k3}")
                
                # 8. Rekam data komprehensif ke CSV lokal
                csv_writer.writerow([
                    datetime.now().isoformat(timespec="seconds"),
                    cnn_pred, f"{cnn_conf:.2f}", qnn_pred, f"{qnn_conf:.2f}",
                    category_class, f"{inst_dba:.2f}", f"{leq_dba:.2f}", f"{rms:.6f}", 
                    status_k3, max_time
                ])
                csv_handle.flush()
                
                end_time = time.time()
                print(f"[*] Total Latensi Dual-Inferensi: {(end_time - start_time):.4f} detik")
                
    except KeyboardInterrupt:
        print("\n[*] Pemantauan dihentikan secara manual.")
    finally:
        if lcd:
            lcd.clear()
            lcd_write(1, 0, "Sistem Mati".center(LCD_COLS))
            time.sleep(1.0)
            lcd.clear()
        csv_handle.close()

if __name__ == "__main__":
    main()