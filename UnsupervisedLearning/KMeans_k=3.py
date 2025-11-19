import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np

# 1. Muat Data dan Pembersihan
df = pd.read_csv("Phising_dataset_predict.csv")

# Pilih fitur untuk unsupervised learning (hapus kolom indeks dan label)
features = df.columns.drop(['Unnamed: 0', 'Phising'])
X = df[features].copy()

# 2. Penskalaan Data
# Penskalaan sangat penting untuk algoritma berbasis jarak seperti K-Means
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=features)

# 3. K-Means Clustering dengan K=3
K = 3
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)

# Tambahkan label klaster ke DataFrame yang diskalakan untuk analisis
X_scaled_df['Cluster'] = cluster_labels
X['Cluster'] = cluster_labels # Tambahkan juga ke DataFrame asli

# 4. Visualisasi

# --- Visualisasi 1: Plot Klaster pada 2D menggunakan PCA ---
# Reduksi Dimensi ke 2 Komponen Utama (PC)
pca = PCA(n_components=2)
principal_components = pca.fit_transform(X_scaled)
pca_df = pd.DataFrame(data=principal_components, columns=['PC1', 'PC2'])
pca_df['Cluster'] = cluster_labels

plt.figure(figsize=(10, 8))
scatter = plt.scatter(pca_df['PC1'], pca_df['PC2'], c=pca_df['Cluster'], cmap='viridis', s=10, alpha=0.6)
plt.title(f'Visualisasi Klaster K-Means (K={K}) menggunakan PCA')
plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
plt.colorbar(scatter, ticks=range(K), label='Cluster Label')
plt.grid(True)
plt.savefig('kmeans_pca_plot.png')
plt.close()
print("Visualisasi 1 (kmeans_pca_plot.png) berhasil disimpan.")

# --- Visualisasi 2: Bar Plot Ukuran Klaster ---
cluster_sizes = X['Cluster'].value_counts().sort_index()

plt.figure(figsize=(8, 6))
cluster_sizes.plot(kind='bar', color=['skyblue', 'lightgreen', 'salmon'])
plt.title(f'Distribusi Ukuran Klaster K-Means (K={K})')
plt.xlabel('Nomor Klaster')
plt.ylabel('Jumlah URL')
plt.xticks(rotation=0)
plt.grid(axis='y', linestyle='--')
plt.savefig('kmeans_cluster_size_bar_plot.png')
plt.close()
print("Visualisasi 2 (kmeans_cluster_size_bar_plot.png) berhasil disimpan.")

# --- Visualisasi 3: Profil Klaster (Rata-rata Fitur yang Diskalakan) ---
# Hitung rata-rata fitur yang diskalakan untuk setiap klaster (centroid)
cluster_profile = X_scaled_df.groupby('Cluster')[features].mean().T

# Ambil 5 fitur teratas dengan perbedaan rata-rata terbesar antar klaster
# Ini membantu untuk menyoroti fitur pembeda utama
diff = cluster_profile.max(axis=1) - cluster_profile.min(axis=1)
top_5_features = diff.nlargest(5).index

# Plot hanya fitur-fitur pembeda utama ini
cluster_profile_top5 = cluster_profile.loc[top_5_features]

fig, ax = plt.subplots(figsize=(12, 7))
cluster_profile_top5.plot(kind='bar', ax=ax, cmap='viridis')
plt.title(f'Profil Klaster K-Means (K={K}): Rata-Rata Fitur Skala')
plt.xlabel('Fitur')
plt.ylabel('Rata-Rata Skala Z-Score')
plt.xticks(rotation=45, ha='right')
plt.legend(title='Klaster', labels=[f'Klaster {i}' for i in range(K)])
plt.grid(axis='y', linestyle='--')
plt.tight_layout()
plt.savefig('kmeans_cluster_profile_bar_plot.png')
plt.close()
print("Visualisasi 3 (kmeans_cluster_profile_bar_plot.png) berhasil disimpan.")

# Tampilkan beberapa hasil klaster
print("\nRingkasan K-Means (K=3):")
print(X['Cluster'].value_counts())
print("\n5 baris pertama dengan label klaster:")
print(X.head())