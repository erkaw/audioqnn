import sounddevice as sd # type: ignore
import numpy as np
from RPLCD.i2c import CharLCD # type: ignore
import time
import sys
import librosa

# --- 1. CONFIGURATION ---
HW_SAMPLE_RATE = 48000
BLOCK_SIZE = int(HW_SAMPLE_RATE * 0.25)  # Windowing 0.25 detik (Fast Response)
AUDIO_CHANNELS = 2
LEFT_CHANNEL_INDEX = 0

# KALIBRASI OFFSET: Khusus STFT 48kHz, nilai ini biasanya bertengger di sekitar 90.0 - 95.0
DB_OFFSET = 93.5  # <--- Ubah & sesuaikan nilai ini berdasarkan SLM fisik Anda
NOISE_FLOOR = 0.0001

# --- 2. LCD I2C SETUP ---
LCD_ADDRESS = 0x27
try:
    lcd = CharLCD('PCF8574', LCD_ADDRESS, port=1, cols=20, rows=4, dotsize=8)
    lcd.clear()
except Exception as e:
    print(f"[-] Gagal memuat LCD: {e}")
    sys.exit(1)

# --- 3. CORE STFT dBA CALCULATION ---
def calculate_instantaneous_dba(audio_data, sample_rate, db_offset):
    if len(audio_data) == 0: 
        return 0.0
    
    # Konversi ke format float32
    audio_data = np.asarray(audio_data, dtype=np.float32)
    
    # Menggunakan STFT bawaan librosa (mencakup pembagian bingkai & Hanning window internal)
    stft = librosa.stft(audio_data)
    freqs = librosa.fft_frequencies(sr=sample_rate)
    a_weights_db = librosa.A_weighting(freqs)
    
    # Konversi bobot desibel ke skala linear
    a_weights_linear = 10 ** (a_weights_db / 20.0)
    
    # Kalikan matriks 2D STFT dengan matriks 1D filter A-Weighting (Broadcasting)
    stft_weighted = np.abs(stft) * a_weights_linear[:, np.newaxis]
    
    # Hitung rata-rata daya dari seluruh komponen matriks spektrum
    power = np.mean(stft_weighted**2)
    
    # Konversi ke desibel dan tambahkan offset kalibrasi
    return 10 * np.log10(power + 1e-10) + db_offset

# --- 4. ENGINE CORE AUDIO CALLBACK ---
last_log_time = 0.0
LOG_INTERVAL = 0.5

def audio_callback(indata, frames, time_info, status):
    global last_log_time
    if status:
        pass

    # Ambil data asli 48kHz channel kiri
    left_channel = indata[:, LEFT_CHANNEL_INDEX].copy()
    
    # Hilangkan komponen DC offset
    centered = left_channel - np.mean(left_channel)
    rms_raw = float(np.sqrt(np.mean(centered ** 2)))

    if rms_raw > NOISE_FLOOR:
        # 1. Hitung Nilai RAW dB (Domain Waktu murni)
        db_raw = 20.0 * np.log10(rms_raw) + DB_OFFSET
        
        # 2. Hitung Nilai dBA berbasis STFT 48kHz
        db_a = calculate_instantaneous_dba(centered, HW_SAMPLE_RATE, DB_OFFSET)
    else:
        db_raw = 0.0
        db_a = 0.0

    # Tampilkan ke LCD sesuai format permintaan Anda
    lcd.cursor_pos = (1, 0)
    lcd.write_string(f"raw: {db_raw:.1f} dB".ljust(20))
    lcd.cursor_pos = (2, 0)
    lcd.write_string(f"dbA: {db_a:.1f} dBA".ljust(20))

    # Log berkala ke Terminal untuk monitoring
    now = time.monotonic()
    if now - last_log_time >= LOG_INTERVAL:
        print(f"[{time.strftime('%H:%M:%S')}] RAW: {db_raw:.1f} dB | dBA: {db_a:.1f} dBA | Offset: {DB_OFFSET}", flush=True)
        last_log_time = now

# --- 5. RUN ENGINE ---
if __name__ == "__main__":
    try:
        lcd.cursor_pos = (0, 0)
        lcd.write_string("--- STFT MONITOR ---".center(20))
        lcd.cursor_pos = (3, 0)
        lcd.write_string("Status: STFT 48K".ljust(20))
        
        print("[*] Menjalankan test hardware dengan metode STFT Librosa (48kHz)...")
        print("[*] Silakan sesuaikan DB_OFFSET pada kode agar nilai dBA cocok dengan SLM fisik.")
        print("[*] Tekan Ctrl+C untuk berhenti.")
        
        with sd.InputStream(device=None, channels=AUDIO_CHANNELS, samplerate=HW_SAMPLE_RATE, 
                            blocksize=BLOCK_SIZE, callback=audio_callback):
            while True:
                time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n[*] Pengujian dihentikan oleh pengguna.")
    finally:
        lcd.clear()
        lcd.cursor_pos = (1, 0)
        lcd.write_string("Test Selesai".center(20))
        time.sleep(1.5)
        lcd.close(clear=True)