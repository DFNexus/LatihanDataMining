# ==============================================================================
# PROYEK AKHIR: ANALISIS KLASIFIKASI PHISHING URL
# FOKUS HANYA PADA GRADIENT BOOSTING
# (Versi Rapi dengan Visualisasi di Akhir)
# ==============================================================================

# Import Library yang Diperlukan
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier # <-- GANTI MODEL
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

# Atur opsi Pandas agar melihat lebih banyak kolom
pd.set_option('display.max_columns', None)
print("Library berhasil di-import.")


# --- 1. AKUISISI & EKSPLORASI DATA ---
file_name = 'Phising_dataset_predict.csv'
try:
    df = pd.read_csv(file_name, index_col=0)
    print(f"Data '{file_name}' berhasil dimuat.")
except FileNotFoundError:
    print(f"ERROR: File '{file_name}' tidak ditemukan.")
    print("Pastikan nama file sudah benar dan berada di folder yang sama.")
    raise

df.dropna(inplace=True)

print("\n--- A. INFORMASI DATA AWAL ---")
print(df.info())
print("\nLima baris pertama:")
print(df.head())
print("\nDistribusi Variabel Target ('Phising'):")
print(df['Phising'].value_counts(normalize=True))


# --- 2. PRA-PEMROSESAN DATA ---
features = [
    'NumDots', 'UrlLength', 'AtSymbol', 'NumDash', 'NumPercent',
    'NumQueryComponents', 'IpAddress', 'HttpsInHostname', 'PathLevel',
    'PathLength', 'NumNumericChars'
]
X = df[features]
y = df['Phising']

# Sama seperti Random Forest, penskalaan tidak wajib untuk Gradient Boosting,
# namun kita tetap melakukannya untuk konsistensi perbandingan.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=features)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled_df, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nUkuran Data Pelatihan: {X_train.shape[0]} baris")
print(f"Ukuran Data Pengujian: {X_test.shape[0]} baris")
print("Data berhasil diproses dan dibagi.")


# --- 3. PELATIHAN MODEL ---
print("\nMemulai pelatihan Model: Gradient Boosting...")
# n_estimators=100 adalah default yang baik
gb_clf = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb_clf.fit(X_train, y_train)
print("Model Gradient Boosting berhasil dilatih.")


# --- 4. MEMBUAT PREDIKSI ---
y_pred = gb_clf.predict(X_test)
y_proba = gb_clf.predict_proba(X_test)[:, 1] # Probabilitas untuk ROC-AUC
print("Prediksi pada data pengujian berhasil dibuat.")


# --- 5. TAMPILKAN METRIK TEKS (KINERJA MODEL) ---
print(f"\n--- HASIL KINERJA: GRADIENT BOOSTING ---")
accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)

print(f"Akurasi: {accuracy:.4f}")
print(f"ROC AUC: {roc_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix (Teks):")
print(confusion_matrix(y_test, y_pred))


# --- 6. KELOMPOK VISUALISASI (UNTUK LAPORAN) ---
# Semua plot akan ditampilkan di bawah ini secara berurutan

print("\n--- MEMULAI PEMBUATAN 3 VISUALISASI ---")

# --- VISUALISASI 1: CONFUSION MATRIX (HEATMAP) ---
print("Menampilkan Visualisasi 1: Confusion Matrix...")
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Sah (0)', 'Phising (1)'],
            yticklabels=['Sah (0)', 'Phising (1)'])
plt.title('Visualisasi 1: Confusion Matrix - Gradient Boosting')
plt.ylabel('Label Aktual')
plt.xlabel('Label Prediksi')
plt.show()

# --- VISUALISASI 2: KURVA ROC (ROC CURVE) ---
print("\nMenampilkan Visualisasi 2: Kurva ROC...")
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc_val = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, 
         label=f'Kurva ROC (Area = {roc_auc_val:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Visualisasi 2: Receiver Operating Characteristic (ROC) - Gradient Boosting')
plt.legend(loc="lower right")
plt.show()

# --- VISUALISASI 3: FEATURE IMPORTANCE (WAWASAN) ---
print(f"\nMenampilkan Visualisasi 3: Feature Importance...")
importances = pd.Series(gb_clf.feature_importances_, index=features).sort_values(ascending=False)

plt.figure(figsize=(10, 8))
sns.barplot(x=importances.values, y=importances.index)
plt.title('Visualisasi 3: Feature Importance - Gradient Boosting')
plt.xlabel('Tingkat Kepentingan Fitur')
plt.ylabel('Fitur')
plt.show()

print("\nWAWASAN (Cara Membaca Feature Importance):")
print(importances)
print(" - Angka yang lebih tinggi berarti fitur tersebut lebih penting/berpengaruh")
print("   bagi model untuk mengambil keputusan.")

# ==============================================================================
# SELESAI
# ==============================================================================