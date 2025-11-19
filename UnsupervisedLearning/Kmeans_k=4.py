import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np

# Tentukan nama file dataset Anda
file_name = "Phising_dataset_predict.csv"
K = 4 # Jumlah klaster yang diinginkan

# --- 1. Pemuatan dan Pembersihan Data ---
df = pd.read_csv(file_name)

# Hapus kolom yang tidak relevan ('Unnamed: 0') dan kolom label ('Phising')
features = df.columns.drop(['Unnamed: 0', 'Phising'])
X = df[features].copy()

# --- 2. Penskalaan Data ---
# Penskalaan penting untuk model berbasis jarak seperti K-Means
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=features)

# --- 3. K-Means Clustering dengan K=4 ---
kmeans = KMeans(n_clusters=K, random_state=42, n_init='auto') 
cluster_labels = kmeans.fit_predict(X_scaled)

# Tambahkan label klaster ke DataFrame asli dan yang diskalakan
X['Cluster'] = cluster_labels 
X_scaled_df['Cluster'] = cluster_labels

# --- 4. Pembuatan Visualisasi (Disimpan ke File PNG) ---

# Visualisasi 1: Plot Klaster pada 2D menggunakan PCA
pca = PCA(n_components=2)
principal_components = pca.fit_transform(X_scaled)
pca_df = pd.DataFrame(data=principal_components, columns=['PC1', 'PC2'])
pca_df['Cluster'] = cluster_labels

plt.figure(figsize=(10, 8))
plt.scatter(pca_df['PC1'], pca_df['PC2'], c=pca_df['Cluster'], cmap='viridis', s=10, alpha=0.6)
plt.title(f'Visualisasi Klaster K-Means (K={K}) menggunakan PCA')
plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
plt.grid(True)
plt.savefig('kmeans_k4_pca_plot.png')
plt.close() # Menutup plot agar tidak ditampilkan di notebook

# Visualisasi 2: Bar Plot Ukuran Klaster
cluster_sizes = X['Cluster'].value_counts().sort_index()
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'] 

plt.figure(figsize=(8, 6))
cluster_sizes.plot(kind='bar', color=colors)
plt.title(f'Distribusi Ukuran Klaster K-Means (K={K})')
plt.xlabel('Nomor Klaster')
plt.ylabel('Jumlah URL')
plt.xticks(rotation=0)
plt.grid(axis='y', linestyle='--')
plt.savefig('kmeans_k4_cluster_size_bar_plot.png')
plt.close() # Menutup plot

# Visualisasi 3: Profil Klaster (Rata-rata Fitur yang Diskalakan)
cluster_profile = X_scaled_df.groupby('Cluster')[features].mean().T
diff = cluster_profile.max(axis=1) - cluster_profile.min(axis=1)
top_6_features = diff.nlargest(6).index
cluster_profile_top6 = cluster_profile.loc[top_6_features]

fig, ax = plt.subplots(figsize=(14, 8))
cluster_profile_top6.plot(kind='bar', ax=ax, colormap='viridis')
plt.title(f'Profil Klaster K-Means (K={K}): Rata-Rata 6 Fitur Pembeda Utama (Skala Z-Score)')
plt.xlabel('Fitur')
plt.ylabel('Rata-Rata Skala Z-Score')
plt.xticks(rotation=45, ha='right')
plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
plt.legend(title='Klaster', labels=[f'Klaster {i}' for i in range(K)])
plt.grid(axis='y', linestyle='--')
plt.tight_layout()
plt.savefig('kmeans_k4_cluster_profile_bar_plot.png')
plt.close() # Menutup plot

# --- 5. Ringkasan Hasil Konsol ---
print("\n--- Ringkasan Hasil K-Means (K=4) ---")
print("Distribusi Ukuran Klaster:")
print(X['Cluster'].value_counts().sort_index())
print("\nCentroid Klaster (Rata-rata fitur yang diskalakan - Transpose):")
print(cluster_profile.T)

print("\n-------------------------------------------")
print("Tiga file visualisasi (PNG) telah tersimpan di direktori kerja Anda.")