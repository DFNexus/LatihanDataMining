import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Dataset
df = pd.read_csv('Phising_dataset_predict.csv')

# 2. Data Cleaning
# Menghapus kolom indeks yang tidak diperlukan
if 'Unnamed: 0' in df.columns:
    df.drop(columns=['Unnamed: 0'], inplace=True)

# Menghapus baris yang memiliki nilai NaN pada kolom target 'Phising'
df.dropna(subset=['Phising'], inplace=True)

# Memastikan tipe data target adalah integer untuk visualisasi yang lebih baik
df['Phising'] = df['Phising'].astype(int)

print("--- Informasi Dataset Setelah Cleaning ---")
print(df.info())
print("\n--- Statistik Deskriptif ---")
print(df.describe())

# 3. Target Variable Analysis (Distribusi Phishing vs Legitimate)
plt.figure(figsize=(8, 6))
sns.countplot(x='Phising', data=df, palette='viridis')
plt.title('Distribusi Target Variable (0: Legitimate, 1: Phishing)')
plt.xlabel('Status Phishing')
plt.ylabel('Jumlah URL')
plt.savefig('target_distribution.png')
plt.close()

# Menampilkan persentase
counts = df['Phising'].value_counts()
print(f"\nLegitimate URLs (0.0): {counts[0]} ({counts[0]/len(df)*100:.1f}%)")
print(f"Phishing URLs (1.0): {counts[1]} ({counts[1]/len(df)*100:.1f}%)")

# 4. Bivariate Analysis - Numerical Features (Boxplots)
numerical_features = ['UrlLength', 'PathLevel', 'PathLength', 'NumDots', 'NumNumericChars']
plt.figure(figsize=(15, 10))
for i, col in enumerate(numerical_features, 1):
    plt.subplot(2, 3, i)
    sns.boxplot(x='Phising', y=col, data=df, palette='Set2')
    plt.title(f'Distribusi {col}')

plt.tight_layout()
plt.savefig('numerical_features_boxplot.png')
plt.close()

# 5. Bivariate Analysis - Binary Features (Countplots)
binary_features = ['AtSymbol', 'IpAddress', 'HttpsInHostname']
plt.figure(figsize=(15, 5))
for i, col in enumerate(binary_features, 1):
    plt.subplot(1, 3, i)
    sns.countplot(x=col, hue='Phising', data=df, palette='coolwarm')
    plt.title(f'Analisis {col}')

plt.tight_layout()
plt.savefig('binary_features_countplot.png')
plt.close()

# 6. Multivariate Analysis - Correlation Heatmap
plt.figure(figsize=(12, 10))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='RdBu_r', fmt='.2f', linewidths=0.5)
plt.title('Correlation Heatmap of Phishing Features')
plt.savefig('correlation_heatmap.png')
plt.close()

print("\nEDA Selesai. Gambar hasil analisis telah disimpan.")