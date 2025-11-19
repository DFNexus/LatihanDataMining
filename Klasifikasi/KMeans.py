import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# --- 1. Memuat dan Mempersiapkan Data ---

# Ganti dengan path file Anda jika perlu
file_path = 'Phising_dataset_predict.csv'

try:
    data = pd.read_csv(file_path)
except FileNotFoundError:
    print(f"Error: File '{file_path}' tidak ditemukan.")
    print("Pastikan file tersebut berada di direktori yang sama dengan script Anda.")
    exit()

# Membersihkan data:
# 1. Kita asumsikan kolom pertama (index 0) adalah ID atau index, kita buang.
#    Jika kolom pertama adalah fitur, jangan jalankan baris di bawah ini.
if 'Unnamed: 0' in data.columns:
    data = data.drop('Unnamed: 0', axis=1)

# 2. K-Means adalah UNSUPERVISED, jadi kita HARUS membuang kolom label 'Phising'
if 'Phising' in data.columns:
    features = data.drop('Phising', axis=1)
    print("Kolom 'Phising' ditemukan dan dihapus untuk unsupervised learning.")
else:
    features = data.copy()
    print("Kolom 'Phising' tidak ditemukan. Menggunakan semua kolom sebagai fitur.")

# --- PENTING: Penskalaan Fitur ---
# K-Means sangat sensitif terhadap skala data karena berbasis jarak.
# Kita perlu menskalakan semua fitur.
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

print("\n--- 2. Menemukan 'k' Terbaik dengan Elbow Method ---")

inertia_values = []
k_range = range(1, 11)  # Kita akan menguji k dari 1 sampai 10

for k in k_range:
    kmeans = KMeans(
        n_clusters=k,
        init='k-means++',  # Inisialisasi cerdas
        n_init=10,         # Jalankan 10x dengan centroid berbeda, pilih yg terbaik
        random_state=42    # Untuk hasil yang konsisten/reproducible
    )
    kmeans.fit(features_scaled)
    inertia_values.append(kmeans.inertia_)

# --- 3. Plotting Elbow Curve ---
print("Membuat plot Elbow Method... Silakan tutup jendela plot untuk melanjutkan.")

plt.figure(figsize=(10, 6))
plt.plot(k_range, inertia_values, marker='o', linestyle='--')
plt.title('Elbow Method untuk Menentukan "k" Optimal')
plt.xlabel('Jumlah Cluster (k)')
plt.ylabel('Inertia (WCSS)')
plt.xticks(k_range)
plt.grid(True)
plt.show()

# --- 4. Melatih Model K-Means Final (Setelah Anda Memilih 'k') ---

# TAHAP INTERAKTIF:
# Lihat plot yang baru saja muncul.
# Temukan titik "siku" di mana kurva mulai melandai.
# GANTI NILAI 'k_terbaik' di bawah ini dengan angka tersebut.
# (Saya akan set default ke 3, tapi Anda HARUS mengubahnya)

k_terbaik = 3  # <--- GANTI SAYA berdasarkan plot Anda!

print(f"\n--- 5. Melatih Model K-Means Final dengan k={k_terbaik} ---")

final_kmeans = KMeans(
    n_clusters=k_terbaik,
    init='k-means++',
    n_init=10,
    random_state=42
)
final_kmeans.fit(features_scaled)

# Menambahkan hasil cluster kembali ke DataFrame asli Anda
data['Cluster'] = final_kmeans.labels_

print("Selesai!")
print(f"Data Anda sekarang memiliki kolom baru bernama 'Cluster' (0 sampai {k_terbaik-1}).")

# Menampilkan 5 baris pertama dari data dengan label cluster baru
print("\nContoh hasil data dengan cluster:")
print(data.head())

# Anda bisa menyimpan hasilnya jika perlu
# data.to_csv('hasil_cluster_phising.csv', index=False)