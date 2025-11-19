import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load hanya kolom yang diperlukan
cols = ['NumDots', 'UrlLength', 'PathLength', 'NumNumericChars', 'NumDash', 'PathLevel']
df = pd.read_csv(r'D:\DATAMINING\UnsupervisedLearning\Phising_dataset_predict.csv')

# Standardisasi manual (hemat memory)
X = df.values
X_mean = np.mean(X, axis=0)
X_std = np.std(X, axis=0)
X_scaled = (X - X_mean) / (X_std + 1e-8)

# DBSCAN sederhana
def simple_dbscan(X, eps=1.5, min_pts=5):
    n = X.shape[0]
    labels = np.full(n, -1)
    cluster_id = 0
    
    for i in range(n):
        if labels[i] != -1:
            continue
            
        # Hitung jarak Euclidean
        diff = X - X[i]
        distances = np.sqrt(np.sum(diff * diff, axis=1))
        neighbors = np.where(distances <= eps)[0]
        
        if len(neighbors) < min_pts:
            continue
            
        labels[i] = cluster_id
        seed_set = list(neighbors)
        seed_set.remove(i)
        
        j = 0
        while j < len(seed_set):
            point = seed_set[j]
            
            if labels[point] == -1:
                labels[point] = cluster_id
                
                diff_j = X - X[point]
                dist_j = np.sqrt(np.sum(diff_j * diff_j, axis=1))
                neighbors_j = np.where(dist_j <= eps)[0]
                
                if len(neighbors_j) >= min_pts:
                    seed_set.extend([x for x in neighbors_j if x not in seed_set])
            
            j += 1
                
        cluster_id += 1
        
    return labels

print("Running DBSCAN...")
labels = simple_dbscan(X_scaled, eps=1.8, min_pts=4)

# HAPUS VARIABEL BESAR
del X_scaled, X
import gc
gc.collect()

# HASIL NUMERIK LENGKAP
print("\n" + "="*50)
print("HASIL DBSCAN")
print("="*50)

unique_labels, counts = np.unique(labels, return_counts=True)
n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
n_noise = counts[0] if unique_labels[0] == -1 else 0

print(f"Cluster ditemukan: {n_clusters}")
print(f"Noise points: {n_noise}")
print(f"Total data: {len(labels)}")

print(f"\nDISTRIBUSI:")
for label, count in zip(unique_labels, counts):
    perc = (count/len(labels)) * 100
    if label == -1:
        print(f"  Noise: {count} ({perc:.1f}%)")
    else:
        print(f"  Cluster {label}: {count} ({perc:.1f}%)")

# Statistik per cluster
print(f"\nSTATISTIK PER CLUSTER:")
for label in unique_labels:
    if label == -1:
        continue
        
    mask = labels == label
    cluster_data = df[mask]
    
    print(f"\nCluster {label} ({len(cluster_data)} points):")
    for col in ['NumDots', 'UrlLength', 'PathLength']:
        if col in cluster_data.columns:
            mean_val = cluster_data[col].mean()
            std_val = cluster_data[col].std()
            print(f"  {col}: {mean_val:.1f} ± {std_val:.1f}")

# Noise analysis
if n_noise > 0:
    noise_data = df[labels == -1]
    print(f"\nNOISE ANALYSIS ({n_noise} points):")
    for col in ['NumDots', 'UrlLength', 'PathLength']:
        if col in noise_data.columns:
            mean_val = noise_data[col].mean()
            print(f"  {col} rata-rata: {mean_val:.1f}")

# VISUALISASI 1: Bar chart distribusi
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
cluster_names = [f'Cluster {l}' if l != -1 else 'Noise' for l in unique_labels]
colors = ['red' if l == -1 else plt.cm.tab10(l % 10) for l in unique_labels]

plt.bar(cluster_names, counts, color=colors, alpha=0.7)
plt.title('Distribusi Cluster', fontweight='bold')
plt.xticks(rotation=45)
for i, v in enumerate(counts):
    plt.text(i, v + max(counts)*0.01, str(v), ha='center')

# VISUALISASI 2: Scatter plot 2 fitur utama
plt.subplot(2, 2, 2)
x_feat = 'UrlLength'
y_feat = 'NumDots'

if x_feat in df.columns and y_feat in df.columns:
    plt.scatter(df[x_feat], df[y_feat], c=labels, cmap='viridis', alpha=0.6, s=20)
    plt.xlabel(x_feat)
    plt.ylabel(y_feat)
    plt.title(f'{x_feat} vs {y_feat}', fontweight='bold')
    plt.colorbar(label='Cluster')

# VISUALISASI 3: Box plot fitur utama per cluster
plt.subplot(2, 2, 3)
if n_clusters > 0:
    plot_data = []
    plot_labels = []
    
    for label in unique_labels:
        if label != -1 and np.sum(labels == label) > 10:  # Minimal 10 points
            feat_values = df[labels == label]['UrlLength'].values
            plot_data.append(feat_values)
            plot_labels.append(f'C{label}')
    
    if plot_data:
        plt.boxplot(plot_data, labels=plot_labels)
        plt.title('Distribusi UrlLength per Cluster', fontweight='bold')
        plt.ylabel('UrlLength')

# VISUALISASI 4: Pie chart
plt.subplot(2, 2, 4)
sizes = [counts[0]] if unique_labels[0] == -1 else []
labels_pie = ['Noise'] if unique_labels[0] == -1 else []

for i, (label, count) in enumerate(zip(unique_labels, counts)):
    if label != -1:
        sizes.append(count)
        labels_pie.append(f'Cluster {label}')

plt.pie(sizes, labels=labels_pie, autopct='%1.1f%%', startangle=90)
plt.title('Komposisi Cluster', fontweight='bold')

plt.tight_layout()
plt.show()

# SIMPAN HASIL
results = pd.DataFrame({
    'Cluster': labels,
    'Cluster_Label': ['Noise' if x == -1 else f'Cluster_{x}' for x in labels]
})

# Gabungkan dengan data asli
for col in df.columns:
    results[col] = df[col].values

results.to_csv('dbscan_light_results.csv', index=False)
print(f"\nHasil disimpan ke: dbscan_light_results.csv")

print("\n" + "="*50)
print("ANALISIS SELESAI")
print("="*50)
print(f"File output: dbscan_light_results.csv")
print(f"Total memory used: Ringan ✓")