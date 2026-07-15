import warnings
import argparse
import csv
import importlib
import os
import pickle
import queue
import time
from datetime import datetime
from pathlib import Path
from collections import deque

import librosa  
import numpy as np
import torch

try:
    sd = importlib.import_module("sounddevice")
except Exception:
    sd = None

try:
    CharLCD = importlib.import_module("RPLCD.i2c").CharLCD
except Exception:
    CharLCD = None

os.environ["OMP_NUM_THREADS"] = "4"

torch.manual_seed(42)
np.random.seed(42)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = SCRIPT_DIR / "results"
DEFAULT_CSV_PATH = SCRIPT_DIR / "results" / "inference_results.csv"

from data_utils import TARGET_SR as MODEL_SAMPLE_RATE, load_and_preprocess_audio
from feature_utils import extract_feature_map
from train import CNN, QNN, device, n_qubits as TRAIN_N_QUBITS, q_depth as TRAIN_Q_DEPTH

# Konfigurasi Audio Hardware & Model
HW_SAMPLE_RATE = 48000
BLOCK_SIZE = int(HW_SAMPLE_RATE * 1.0) # Pemrosesan per 1 detik penuh
AUDIO_CHANNELS = 2
LEFT_CHANNEL_INDEX = 0

# Konfigurasi QNN & Fitur Matrix
N_QUBITS = TRAIN_N_QUBITS
Q_DEPTH = TRAIN_Q_DEPTH
DB_OFFSET = 93.5 # Kalibrasi offset dBA mikrofon
NOISE_FLOOR = 0.0001

# Konfigurasi I2C LCD
LCD_ADDRESS = 0x27
LCD_COLS = 20
LCD_ROWS = 4
lcd = None

DEFAULT_CLASS_NAMES = {
    0: "air_conditioner",
    1: "car_horn",
    2: "drilling",
    3: "engine_idling",
    4: "jackhammer",
    5: "siren",
}

RAW_CLASS_TO_CATEGORY = {
    "air_conditioner": "Machinery",
    "car_horn": "Transportation",
    "drilling": "Machinery",
    "engine_idling": "Transportation",
    "jackhammer": "Machinery",
    "siren": "Industrial",
}

# Standar Utama Regulasi Nasional
REGULASI_RI_LIMITS = {
    "Transportation": {
        "NAB": 70.0, 
        "WARNING": 55.0, 
        "SUMBER": "KepmenLH 48/1996"
    },
    "Machinery": {
        "NAB": 85.0, 
        "WARNING": 80.0, 
        "SUMBER": "Permenaker 5/2018"
    },
    "Industrial": {
        "NAB": 85.0, 
        "WARNING": 80.0, 
        "SUMBER": "Permenaker 5/2018"
    },
}

# ==========================================
# 1. SETUP ARGPARSE & UTILITAS LOGGER
# ==========================================
def resolve_default_model_path(model_type, feature_mode):
    return DEFAULT_MODEL_DIR / f"{model_type}_{feature_mode}_model.pth"

def resolve_default_preprocessor_path(feature_mode):
    return DEFAULT_MODEL_DIR / f"qnn_{feature_mode}_preprocessor.pkl"

def parse_args():
    parser = argparse.ArgumentParser(description="Real-time inference untuk model CNN/QNN hasil training terbaru")
    parser.add_argument("--model", type=str, default=None, help="Path ke model checkpoint (.pth). Jika kosong, dipilih dari --model-type dan --feature-mode")
    parser.add_argument("--model-type", type=str, choices=["auto", "cnn", "qnn"], default="auto", help="Jenis model yang dipakai")
    parser.add_argument("--feature-mode", type=str, choices=["mfcc", "logmel"], default="mfcc", help="Mode fitur yang dipakai saat inference")
    parser.add_argument("--preprocessor", type=str, default=None, help="Path ke preprocessor PCA/scaler untuk QNN (.pkl)")
    parser.add_argument("--csv", type=str, default=str(DEFAULT_CSV_PATH), help="Path ke file CSV output")
    parser.add_argument("--device", type=int, default=None, help="ID perangkat audio input (default: default input device)")
    parser.add_argument("--no-lcd", action="store_true", help="Nonaktifkan tampilan LCD I2C")
    parser.add_argument("--db-offset", type=float, default=DB_OFFSET, help="Mic calibration offset")
    return parser.parse_args()

def init_csv_writer(csv_path):
    csv_file = Path(csv_path)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_file.exists()
    handle = open(csv_file, "a", newline="", encoding="utf-8")
    writer = csv.writer(handle)
    if not file_exists:
        writer.writerow([
            "timestamp", "prediction_raw", "prediction_category", "confidence_percent", 
            "inst_dba", "leq_dba", "rms", "status_k3", "max_exposure_time", "dasar_hukum"
        ])
        handle.flush()
    return handle, writer

def write_csv_row(writer, status_k3, prediction_raw, prediction_category, confidence, inst_dba, leq_dba, rms, max_time, dasar_hukum=""):
    writer.writerow([
        datetime.now().isoformat(timespec="seconds"),
        prediction_raw, prediction_category, f"{confidence:.2f}", f"{inst_dba:.2f}", 
        f"{leq_dba:.2f}", f"{rms:.6f}", status_k3, max_time, dasar_hukum
    ])

# ==========================================
# 2. SEKTOR DRIVER INTERFACE LCD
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

# ==========================================
# 3. KALKULASI LOGARITMIK dBA, Leq, & WAKTU PAPARAN
# ==========================================
def calculate_instantaneous_dba(audio_data, sample_rate, db_offset):
    if len(audio_data) == 0: return 0.0
    stft = librosa.stft(audio_data)
    freqs = librosa.fft_frequencies(sr=sample_rate)
    # Bungkus bagian ini untuk menyembunyikan warning divide by zero di 0 Hz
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
    return 10 * np.log10(rata_rata_energi)

def calculate_max_exposure_time(leq_dba):
    """
    Mengotomatisasi Tabel Permenaker No. 5 Tahun 2018 menggunakan prinsip Halving Rate 3dB.
    Menerjemahkan Leq secara dinamis menjadi string Jam/Menit/Detik.
    """
    if leq_dba <= 85.0:
        return ">8 Jam"
    if leq_dba >= 140.0:
        return "Tdk Boleh Papar" # Batas absolut impulsif/puncak tertinggi
        
    # Rumus Kebisingan Industri RI: T = 8 / (2^((Leq - 85)/3))
    t_hours = 8.0 / (2.0 ** ((leq_dba - 85.0) / 3.0))
    
    if t_hours >= 1.0:
        return f"{t_hours:.2f} Jam"
    elif (t_hours * 60.0) >= 1.0:
        t_minutes = t_hours * 60.0
        return f"{t_minutes:.2f} Menit"
    else:
        t_seconds = t_hours * 3600.0
        return f"{t_seconds:.2f} Detik"

# ==========================================
# 4. DATA PREPROCESSING & 2D FUSION FEATURE
# ==========================================
def extract_inference_feature_map(y, sr=MODEL_SAMPLE_RATE, feature_mode="mfcc"):
    if y is None or len(y) == 0:
        return None

    if feature_mode not in {"mfcc", "logmel"}:
        raise ValueError(f"feature_mode tidak dikenal: {feature_mode}")

    return extract_feature_map(y, sr=sr, feature_mode=feature_mode)

# ==========================================
# 5. LOAD MODEL & PREPROCESSOR
# ==========================================
def normalize_class_names(class_names):
    if isinstance(class_names, dict):
        return class_names
    if isinstance(class_names, list):
        return {idx: name for idx, name in enumerate(class_names)}
    return DEFAULT_CLASS_NAMES


def infer_model_type_from_path(model_path):
    name = Path(model_path).stem.lower()
    if name.startswith("cnn_"):
        return "cnn"
    if name.startswith("qnn_"):
        return "qnn"
    return None


def load_preprocessor(preprocessor_path):
    if preprocessor_path is None:
        return None

    with open(preprocessor_path, "rb") as handle:
        return pickle.load(handle)


def load_model_bundle(model_path, model_type=None, preprocessor_path=None):
    checkpoint = torch.load(model_path, map_location=device)
    checkpoint_model_type = checkpoint.get("model_type") or infer_model_type_from_path(model_path)
    resolved_model_type = checkpoint_model_type if model_type in {None, "auto"} else model_type
    if resolved_model_type not in {"cnn", "qnn"}:
        raise ValueError("Tidak bisa menentukan tipe model. Gunakan --model-type atau pakai nama file checkpoint yang jelas.")

    class_names = normalize_class_names(checkpoint.get("class_names", DEFAULT_CLASS_NAMES))
    n_classes = int(checkpoint.get("n_classes", len(class_names)))

    if resolved_model_type == "cnn":
        model = CNN(n_classes=n_classes).to(device)
        preprocessor = None
    else:
        model = QNN(n_classes=n_classes, n_qubits=N_QUBITS, q_depth=Q_DEPTH).to(device)
        resolved_preprocessor_path = preprocessor_path or checkpoint.get("preprocessor_path")
        if resolved_preprocessor_path is None:
            candidate = resolve_default_preprocessor_path(checkpoint.get("feature_mode", "mfcc"))
            resolved_preprocessor_path = candidate if candidate.exists() else None
        if resolved_preprocessor_path is None or not Path(resolved_preprocessor_path).exists():
            raise FileNotFoundError(
                "QNN membutuhkan preprocessor PCA/scaler yang disimpan saat training. "
                "Jalankan training terbaru agar file qnn_*_preprocessor.pkl tersedia, atau berikan --preprocessor."
            )
        preprocessor = load_preprocessor(resolved_preprocessor_path)

    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, class_names, checkpoint, preprocessor


def prepare_model_input(feature_map, model_type, preprocessor=None):
    if model_type == "cnn":
        return torch.tensor(feature_map, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

    if preprocessor is None or "scaler" not in preprocessor or "pca" not in preprocessor:
        raise ValueError("Preprocessor QNN tidak lengkap. Dibutuhkan scaler dan PCA dari training.")

    flat = feature_map.reshape(1, -1)
    scaled = preprocessor["scaler"].transform(flat)
    projected = preprocessor["pca"].transform(scaled)
    return torch.tensor(projected, dtype=torch.float32).to(device)

# ==========================================
# 6. EVALUASI DAN STRUKTUR RESUME OUTPUT
# ==========================================
def classify_exposure_level(class_name, leq_dba, inst_dba):
    if class_name is None: 
        return "AMAN", "N/A", ">8 Jam"

    config = REGULASI_RI_LIMITS.get(str(class_name), REGULASI_RI_LIMITS["Industrial"])
    dasar_hukum = config["SUMBER"]
    
    # Hitung batas paparan waktu khusus untuk kluster Industri/Mesin (Permenaker)
    if dasar_hukum == "Permenaker 5/2018":
        max_time = calculate_max_exposure_time(leq_dba)
    else:
        # Untuk transportasi/lingkungan luar (KepmenLH) tidak memakai pembagian jam shift kerja, melainkan baku mutu tetap
        max_time = "BakuMutu Lingk"

    if leq_dba < config["WARNING"]:
        return "AMAN", dasar_hukum, max_time
    elif leq_dba <= config["NAB"]:
        return "WASPADA", dasar_hukum, max_time
    else:
        return "BAHAYA", dasar_hukum, max_time

def render_lcd_state(status, prediction_raw=None, prediction_category=None, conf=None, leq=None, inst_dba=None, inst_db=None, status_k3="AMAN", max_time=">8J"):
    if lcd is None: return
    
    if status != "Listening":
        lcd.clear()
        lcd_write(1, 0, f"Stat: {status}".center(LCD_COLS))
        return

    # Amankan nilai fallback agar tidak error jika None
    raw_val = inst_db if inst_db is not None else 0.0
    dba_val = inst_dba if inst_dba is not None else 0.0
    leq_val = leq if leq is not None else 0.0
    conf_val = conf if conf is not None else 0.0

    lcd_write(0, 0, f"Z:{raw_val:5.1f} | A:{dba_val:5.1f}".ljust(LCD_COLS))
    lcd_write(1, 0, f"Leq:{leq_val:4.1f} | Max:{max_time}".ljust(LCD_COLS))    
    if prediction_raw:
        pred_short = prediction_raw[:9] # Potong nama class max 9 huruf
        lcd_write(2, 0, f"Cls:{pred_short} {conf_val:2.0f}%".ljust(LCD_COLS))
    else:
        lcd_write(2, 0, "Cls: --".ljust(LCD_COLS))
    cat_short = prediction_category[:6] if prediction_category else "--"
    lcd_write(3, 0, f"K3:{status_k3[:7]} ({cat_short})".ljust(LCD_COLS))

# ==========================================
# 7. ENGINE UTAMA PIPELINE AUDIO REAL-TIME
# ==========================================
def main():
    args = parse_args()
    init_lcd(not args.no_lcd)

    model_path = Path(args.model) if args.model else resolve_default_model_path(args.model_type, args.feature_mode)
    preprocessor_path = Path(args.preprocessor) if args.preprocessor else None
    
    print(f"[*] Memuat model: {model_path}")
    try:
        model, class_names, checkpoint, preprocessor = load_model_bundle(
            model_path,
            model_type=args.model_type,
            preprocessor_path=preprocessor_path,
        )
    except Exception as e:
        print(f"[-] Gagal memuat model: {e}")
        lcd_write(1, 0, "MODEL ERROR")
        return
        
    csv_handle, csv_writer = init_csv_writer(args.csv)
    audio_queue = queue.Queue()
    dba_history = deque(maxlen=600) # Buffer Geser 10 Menit untuk Akurasi Leq
    
    def audio_callback(indata, frames, time_info, status):
        left_channel = indata[:, LEFT_CHANNEL_INDEX].copy()
        audio_queue.put(left_channel)

    feature_mode = checkpoint.get("feature_mode", args.feature_mode)
    print(f"[*] Mengaktifkan pemantauan real-time dengan feature_mode={feature_mode} dan model_type={args.model_type}")
    render_lcd_state("Listening")

    try:
        with sd.InputStream(device=args.device, channels=AUDIO_CHANNELS, 
                            samplerate=HW_SAMPLE_RATE, blocksize=BLOCK_SIZE, 
                            callback=audio_callback):
            while True:
                audio_window = audio_queue.get() 
                start_time = time.time()
                # 1. Zero-centering data asli 48 kHz
                centered_48k = audio_window - np.mean(audio_window)
                rms = float(np.sqrt(np.mean(centered_48k ** 2)))
                
                # 2. Hitung Nilai RAW dB dan dBA pada resolusi asli 48 kHz (HW_SAMPLE_RATE)
                db_raw = 20.0 * np.log10(max(rms, 1e-12)) + args.db_offset
                inst_dba = calculate_instantaneous_dba(centered_48k, HW_SAMPLE_RATE, args.db_offset)
                
                if rms < NOISE_FLOOR:
                    render_lcd_state("Silence", leq=0.0, inst_dba=0.0, inst_db=0.0, status_k3="AMAN", max_time=">8 Jam")
                    print(f"[{time.strftime('%H:%M:%S')}] KONDISI SUNYI")
                    continue

                dba_history.append(inst_dba)
                leq_dba = calculate_leq(list(dba_history))

                # 3. BARU LAKUKAN DOWNSAMPLE ke 16 kHz untuk kebutuhan model AI
                audio_16k = centered_48k[::3]
                # Pastikan sinyal 16k tetap zero-centered
                centered = audio_16k - np.mean(audio_16k) 

                # Ekstraksi fitur AI menggunakan data yang sudah di-downsample
                features = extract_inference_feature_map(centered, MODEL_SAMPLE_RATE, feature_mode=feature_mode)
                if features is None: continue
                
                tensor = prepare_model_input(features, args.model_type, preprocessor=preprocessor)
                with torch.no_grad():
                    logits = model(tensor)
                    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                    pred_idx = int(np.argmax(probs))
                    confidence = float(probs[pred_idx] * 100.0)
                
                pred_class = class_names.get(pred_idx, "Unknown")
                category_class = RAW_CLASS_TO_CATEGORY.get(pred_class, "Industrial")
                
                # Evaluasi Status K3 & Hitung Durasi Toleransi Kerja Paparan
                status_k3, hukum_ref, max_time = classify_exposure_level(category_class, leq_dba, inst_dba)
                
                # Tampilkan ke LCD & Terminal Output
                # Tampilkan hasil kalkulasi & prediksi lengkap ke LCD 2004
                render_lcd_state(
                    "Listening",
                    prediction_raw=pred_class,
                    prediction_category=category_class,
                    conf=confidence,
                    leq=leq_dba,        # Mengirim nilai Leq hasil kalkulasi buffer
                    inst_dba=inst_dba,  # Mengirim nilai dBA instan 48kHz
                    inst_db=db_raw,     # Mengirim nilai Raw dB mentah
                    status_k3=status_k3,
                    max_time=max_time
                )
                print(f"[{time.strftime('%H:%M:%S')}] raw={pred_class[:14]} | k3={category_class[:14]} | conf={confidence:.1f}% | Leq:{leq_dba:.1f} dBA | Max Paparan Kerja: {max_time} | [{status_k3}]")
                
                # Simpan Log ke File CSV
                write_csv_row(csv_writer, status_k3, pred_class, category_class, confidence, inst_dba, leq_dba, rms, max_time, hukum_ref)
                csv_handle.flush()
                end_time = time.time() # ---> HENTIKAN STOPWATCH DI SINI
                latency = end_time - start_time
                print(f"[*] Total Latensi Pemrosesan: {latency:.4f} detik")
                
    except KeyboardInterrupt:
        print("\n[*] Pemantauan dihentikan secara manual.")
    finally:
        if lcd:
            lcd.clear()
            lcd_write(1, 0, "Sistem Mati")
            time.sleep(1.5)
            lcd.clear()
        if csv_handle: csv_handle.close()

if __name__ == "__main__":
    main()