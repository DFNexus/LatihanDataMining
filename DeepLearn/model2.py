import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# Cek apakah menggunakan GPU
print("GPU Available: ", tf.config.list_physical_devices('GPU'))
print("TensorFlow version:", tf.__version__)

# Load dataset
print("Loading dataset...")
df = pd.read_csv('Phising_dataset_predict.csv')

# Preprocessing cepat
df_clean = df.dropna().iloc[:, 1:]  # Drop NaN dan kolom pertama
print(f"Cleaned dataset shape: {df_clean.shape}")

# Split data dengan sample yang lebih kecil untuk testing cepat
sample_size = min(1000, len(df_clean))  # Gunakan sample lebih kecil untuk testing
if sample_size < len(df_clean):
    df_sample = df_clean.sample(sample_size, random_state=42)
else:
    df_sample = df_clean

print(f"Using sample size: {len(df_sample)}")

X = df_sample.drop('Phising', axis=1)
y = df_sample['Phising']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model yang lebih sederhana dan cepat
def create_fast_dnn(input_dim):
    model = Sequential([
        Dense(32, activation='relu', input_shape=(input_dim,)),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.01),  # Learning rate lebih besar
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# Create model
input_dim = X_train_scaled.shape[1]
model = create_fast_dnn(input_dim)

print("\nModel Summary:")
model.summary()

# Training dengan epoch lebih sedikit
print("\nTraining model (fast version)...")
history = model.fit(
    X_train_scaled, y_train,
    epochs=30,  # Kurangi epoch
    batch_size=64,  # Increase batch size
    validation_split=0.2,
    verbose=1
)

# Evaluate
train_loss, train_accuracy = model.evaluate(X_train_scaled, y_train, verbose=0)
test_loss, test_accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)

print(f"\nResults:")
print(f"Training Accuracy: {train_accuracy:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")

# Predictions
y_pred_proba = model.predict(X_test_scaled, verbose=0)
y_pred = (y_pred_proba > 0.5).astype(int)

# VISUALIZATION 1: Training History (Quick)
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
plt.plot(history.history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], 'b-', label='Training Loss', linewidth=2)
plt.plot(history.history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# VISUALIZATION 2: Confusion Matrix (Quick)
plt.figure(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# VISUALIZATION 3: Quick Feature Importance
first_layer_weights = model.layers[0].get_weights()[0]
feature_importance = np.mean(np.abs(first_layer_weights), axis=1)

importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': feature_importance
}).sort_values('Importance', ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(importance_df['Feature'], importance_df['Importance'])
plt.title('Feature Importance')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.show()

print(f"\nTraining completed! Final Test Accuracy: {test_accuracy:.4f}")