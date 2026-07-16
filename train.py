import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import pennylane as qml
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Import utilitas preprocessing
from preprocessing import (
    dataset_audio,
    CLASS_NAMES,
    balance_dataset_by_class,
    load_urbansound8k_data,
    print_class_distribution,
)

# Set seeds untuk konsistensi eksperimen
torch.manual_seed(42)
np.random.seed(42)

# Hyperparameter Pelatihan
n_qubits = 6                 # 6 Qubits -> Amplitude Encoding memetakan 2^6 = 64 dimensi input
q_depth = 4                  # Kedalaman sirkuit v  ariasi (Ansatz)
batch_size = 4               # Batch kecil aman untuk komputasi kuantum kuantum
num_epochs = 15              # Dapat ditingkatkan sesuai kebutuhan komputasi
step = 0.0001                # Learning rate
gamma_lr_scheduler = 0.1     # Pengurang LR otomatis
q_delta = 0.01               # Inisiasi awal parameter kuantum

# Setup device kalau tersedia GPU, jika tidak gunakan CPU
# Tidak kepakai karena Raspberry Pi 5
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"[*] Menjalankan pelatihan pada Device: {device}")

# Inisialisasi simulator kuantum Pennylane
dev = qml.device("lightning.qubit", wires=n_qubits)

# Model CNN (Convolutional Neural Network) untuk baseline
class CNN(nn.Module):
    def __init__(self, n_classes):
        super(CNN, self).__init__()
        self.features = nn.Sequential(
            # Input: [batch_size, 1, 64, 64] (Log-Mel Spectrogram)
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),  # Output: [32, 32, 32]
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),  # Output: [64, 16, 16]
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),  # Output: [128, 8, 8]

            nn.AdaptiveAvgPool2d((4, 4)) # Output: [128, 4, 4]
        )
        self.classifier = nn.Sequential(
            nn.Linear(2048, 256),  # 128*4*4 = 2048, tapi kita pakai adaptive pooling ke 4x4
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# Model QNN (Quantum Neural Network) dengan Amplitude Encoding
@qml.qnode(dev, interface="torch")
def variational_quantum_circuit(features, weights, wires):
    # Amplitude encoding: 64 fitur klasik dipetakan ke 6 Qubit (2^6 = 64)
    qml.AmplitudeEmbedding(features, wires=wires, pad_with=0.0, normalize=True)
    qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

class QNN(nn.Module):
    def __init__(self, n_classes, n_qubits, q_depth):
        super(QNN, self).__init__()
        self.n_qubits = n_qubits
        self.q_depth = q_depth
        
        # Ekstraktor Fitur Klasik untuk mengompresi gambar 64x64
        self.classical_prep = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 64 -> 32
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32 -> 16
            nn.AdaptiveAvgPool2d((4, 4))  # -> 32 x 4 x 4 = 512 fitur
        )

        # Jembatan Linear untuk memastikan output tepat 64 fitur klasik (2^6)
        self.fc_bridge = nn.Linear(512, 64)

        # Parameter rotasi Qubit yang bisa dilatih
        self.q_weights = nn.Parameter(torch.randn(q_depth, n_qubits, 3))
        self.post_linear = nn.Linear(n_qubits, n_classes)
    
    def forward(self, x):
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = self.classical_prep(x)  # -> [Batch, 32, 4, 4]
        x = x.view(x.size(0), -1)   # Flatten -> [Batch, 512]
        x = self.fc_bridge(x)       # Map -> [Batch, 64]
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        # Evaluasi batch sirkuit kuantum secara aman
        q_outputs = []
        for sample in x:
            sample_clean = torch.nan_to_num(sample, nan=0.0, posinf=0.0, neginf=0.0)
            norm = torch.norm(sample_clean, p=2)
            norm_val = norm.item() # Konversi ke float Python murni untuk menghindari bug tensor
            if np.isnan(norm_val) or np.isinf(norm_val) or norm_val <= 1e-8:
                # Jika terdeteksi aneh/kosong/hening, buat vektor flat yang valid secara matematis
                # Norma L2 dari vektor [1/8, 1/8, ..., 1/8] sepanjang 64 dimensi adalah tepat 1.0 (sqrt(64) = 8.0)
                sample_norm = torch.ones_like(sample_clean) / 8.0
            else:
                sample_norm = sample_clean / norm_val
            if torch.isnan(sample_norm).any() or torch.isinf(sample_norm).any():
                sample_norm = torch.zeros_like(sample_clean)
                sample_norm[0] = 1.0
            sample_cpu = sample_norm.to("cpu")
            weights_cpu = self.q_weights.to("cpu")
            q_out = variational_quantum_circuit(sample_cpu, weights_cpu, wires=range(self.n_qubits))
            
            # Kembalikan hasilnya ke device aktif (CPU/CUDA)
            q_out_tensor = torch.stack(q_out).to(self.fc_bridge.weight.device)
            q_outputs.append(q_out_tensor)
            
        q_features = torch.stack(q_outputs)   # -> [Batch, 6]
        logits = self.post_linear(q_features)  # -> [Batch, n_classes]
        return logits

# Training & Evaluation Functions
def train_model(model, name, train_loader, test_loader, criterion):
    print(f"\n>>> Memulai Pelatihan Model: {name}")
    optimizer = torch.optim.Adam(model.parameters(), lr=step)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=gamma_lr_scheduler)
    
    best_acc = 0.0
    history_losses, history_accs, history_times = [], [], []
    
    for epoch in range(num_epochs):
        epoch_start = time.time()
        model.train()
        total_loss, correct, total = 0, 0, 0
        
        pbar = tqdm(train_loader, desc=f"{name} - Epoch {epoch+1}/{num_epochs}", leave=False)
        for batch_features, batch_labels in pbar:
            batch_features = torch.nan_to_num(batch_features, nan=0.0)
            batch_features, batch_labels = batch_features.to(device), batch_labels.to(device)
            logits = model(batch_features)
            loss = criterion(logits, batch_labels)
            
            optimizer.zero_grad()
            loss.backward()
            for param in model.parameters():
                if param.grad is not None:
                    param.grad = torch.nan_to_num(param.grad, nan=0.0, posinf=0.0, neginf=0.0)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(logits.data, 1)
            correct += (predicted == batch_labels).sum().item()
            total += batch_labels.size(0)
            
        train_acc = 100 * correct / total
        test_acc, _, _ = evaluate_model(model, test_loader)
        scheduler.step()
        
        avg_loss = total_loss / len(train_loader)
        history_losses.append(avg_loss)
        history_accs.append(test_acc)
        epoch_time = time.time() - epoch_start
        history_times.append(epoch_time)
        
        if test_acc > best_acc:
            best_acc = test_acc
            
        print(f"[{name}] Epoch {epoch+1:02d}: Loss={avg_loss:.4f} | Acc Train={train_acc:.2f}% | Acc Test={test_acc:.2f}% | Time={epoch_time:.2f}s")
        
    return best_acc, history_losses, history_accs, history_times

def evaluate_model(model, dataloader):
    model.eval()
    correct, total = 0, 0
    all_preds, all_labs = [], []
    with torch.no_grad():
        for batch_features, batch_labels in dataloader:
            batch_features, batch_labels = batch_features.to(device), batch_labels.to(device)
            logits = model(batch_features)
            _, predicted = torch.max(logits.data, 1)
            correct += (predicted == batch_labels).sum().item()
            total += batch_labels.size(0)
            all_preds.extend(predicted.cpu().numpy())
            all_labs.extend(batch_labels.cpu().numpy())
    return 100 * correct / total, all_preds, all_labs

def main():
    start_time = time.time()
    
    # 1. Load Data
    all_files, all_labels, report_tracker, raw_class_counts = load_urbansound8k_data()
    print(f"[*] Tipe Data report_tracker: {type(report_tracker)}")
    print("[*] Sampel isi report_tracker:")
    print(report_tracker[:5] if isinstance(report_tracker, list) else list(report_tracker.items())[:5])
    all_labels = np.array(all_labels)
    n_classes = len(CLASS_NAMES)
    print("\n[*] Distribusi semua class mentah UrbanSound8K:")
    for raw_name, count in sorted(raw_class_counts.items()):
        print(f"  - {raw_name:<20}: {count} audio")

    # 2. Balancing Dataset
    all_files, all_labels = balance_dataset_by_class(all_files, all_labels, seed=42)
    all_labels = np.array(all_labels)
    print("\n[*] Distribusi setelah balancing (5 Kelas target):")
    print_class_distribution("  Total per kelas:", all_labels)

    # 3. Train-Test Split (80/20)
    train_files, test_files, train_labels, test_labels = train_test_split(
        all_files, all_labels, test_size=0.2, random_state=42, stratify=all_labels
    )
    print("\n[*] Distribusi setelah train-test split:")
    print_class_distribution("  Train split:", train_labels)
    print_class_distribution("  Test split :", test_labels)

    # 4. Membangun Dataset & Loader
    train_dataset = dataset_audio(train_files, train_labels)
    test_dataset = dataset_audio(test_files, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Setup bobot loss untuk kelas imbang
    class_counts = np.bincount(train_labels, minlength=n_classes)
    class_weights = torch.tensor(len(train_labels) / (n_classes * np.maximum(class_counts, 1)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    os.makedirs("results", exist_ok=True)
    results = {}

    # 5. Latih Model CNN
    cnn_model = CNN(n_classes=n_classes).to(device)
    cnn_start = time.time()
    cnn_acc, cnn_losses, cnn_accs, cnn_times = train_model(cnn_model, "CNN", train_loader, test_loader, criterion)
    cnn_total_time = time.time() - cnn_start
    _, cnn_preds, true_labs = evaluate_model(cnn_model, test_loader)
    results["cnn"] = {
        "best_acc": cnn_acc, "losses": cnn_losses, "accs": cnn_accs, "times": cnn_times, "total_time": cnn_total_time, "preds": cnn_preds, "true": true_labs
    }

    # 6. Latih Model QNN
    qnn_model = QNN(n_classes=n_classes, n_qubits=n_qubits, q_depth=q_depth).to(device)
    qnn_start = time.time()
    qnn_acc, qnn_losses, qnn_accs, qnn_times = train_model(qnn_model, "QNN", train_loader, test_loader, criterion)
    qnn_total_time = time.time() - qnn_start
    _, qnn_preds, _ = evaluate_model(qnn_model, test_loader)
    results["qnn"] = {
        "best_acc": qnn_acc, "losses": qnn_losses, "accs": qnn_accs, "times": qnn_times, "total_time": qnn_total_time, "preds": qnn_preds, "true": true_labs
    }

    # 7. Simpan Model Terbaik
    print("\n[*] Menyimpan bobot model terbaik...")
    torch.save(cnn_model.state_dict(), "results/cnn_model.pth")
    torch.save(qnn_model.state_dict(), "results/qnn_model.pth")
    print("[+] Model CNN Klasik berhasil disimpan ke: results/cnn_model.pth")
    print("[+] Model QNN Kuantum berhasil disimpan ke: results/qnn_model.pth")

    # 8. Ringkasan Akhir
    print("\n>>> Ringkasan Akhir:")
    print(f"Akurasi Terbaik CNN: {results['cnn']['best_acc']:.2f}%")
    print(f"Akurasi Terbaik QNN: {results['qnn']['best_acc']:.2f}%")
    print(f"Waktu Total CNN    : {results['cnn']['total_time']:.2f} detik")
    print(f"Waktu Total QNN    : {results['qnn']['total_time']:.2f} detik")
    print("="*50)

    target_names = [CLASS_NAMES[i] for i in range(n_classes)]
    print("\n[Laporan Evaluasi] CNN:")
    print(classification_report(true_labs, results['cnn']['preds'], target_names=target_names, zero_division=0))

    print("\n[Laporan Evaluasi] QNN:")
    print(classification_report(true_labs, results['qnn']['preds'], target_names=target_names, zero_division=0))

    # Simpan Confusion Matrix
    print("\n[*] Membuat visualisasi Confusion Matrix...")
    cm_cnn = confusion_matrix(true_labs, results['cnn']['preds'])
    cm_qnn = confusion_matrix(true_labs, results['qnn']['preds'])

    plt.figure(figsize=(15, 6))

    # Subplot 1: Confusion Matrix CNN
    plt.subplot(1, 2, 1)
    sns.heatmap(cm_cnn, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names, cbar=False)
    plt.title("Confusion Matrix - CNN Klasik")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=25, ha='right')

    # Subplot 2: Confusion Matrix QNN
    plt.subplot(1, 2, 2)
    sns.heatmap(cm_qnn, annot=True, fmt='d', cmap='Oranges', 
                xticklabels=target_names, yticklabels=target_names, cbar=False)
    plt.title("Confusion Matrix - QNN Kuantum")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=25, ha='right')

    plt.tight_layout()
    plt.savefig("results/komparasi_confusion_matrix.png", bbox_inches='tight', dpi=300)
    plt.close()

    # Simpan Visualisasi Loss dan Akurasi
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(cnn_losses, label="CNN Loss", color="blue", linestyle="--")
    plt.plot(qnn_losses, label="QNN Loss", color="orange")
    plt.title("Kurva Loss Pelatihan")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(cnn_accs, label="CNN Test Acc", color="blue", linestyle="--")
    plt.plot(qnn_accs, label="QNN Test Acc", color="orange")
    plt.title("Kurva Akurasi Pengujian")
    plt.xlabel("Epoch")
    plt.ylabel("Akurasi (%)")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("results/komparasi_kurva.png", bbox_inches='tight', dpi=300)
    plt.close()

    print(f"\n[*] Selesai! Seluruh grafik visualisasi disimpan di direktori 'results/'.")
    print(f"Total Waktu Proses: {(time.time() - start_time):.2f} detik.")

    print("\n[*] Membuat visualisasi arsitektur Sirkuit QNN...")
    
    # 1. Buat data dummy dengan bentuk (shape) yang sesuai hyperparameter
    dummy_features = np.random.random(64)  # 2^6 = 64 fitur klasik
    dummy_weights = np.random.random((q_depth, n_qubits, 3))  # Shape ansatz: (4, 6, 3)
    
    # 2. Gambar versi Teks di Terminal (dengan level="device" agar strongly unroll)
    print("\n[Arsitektur Sirkuit Kuantum - Teks]:")
    print(qml.draw(variational_quantum_circuit, level="device")(
        dummy_features, dummy_weights, wires=range(n_qubits)
    ))
    
    # 3. Gambar versi Grafik (Matplotlib) dan simpan ke folder results/
    fig, ax = qml.draw_mpl(variational_quantum_circuit, level="device")(
        dummy_features, dummy_weights, wires=range(n_qubits)
    )
    fig.suptitle("Arsitektur Sirkuit VQC (Detail)", fontsize=16)
    plt.savefig("results/arsitektur_sirkuit_qnn.png", bbox_inches='tight', dpi=300)
    plt.close() # Menutup figure agar tidak mengganggu plotting confusion matrix nanti
    print("[+] Gambar sirkuit detail berhasil disimpan di: results/arsitektur_sirkuit_qnn.png\n")
    # =========================================================================

    # 6. Latih Model QNN (Kode asli kamu setelah ini)
    qnn_model = QNN(n_classes=n_classes, n_qubits=n_qubits, q_depth=q_depth).to(device)

if __name__ == "__main__":
    main()