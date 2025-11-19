import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import regularizers

# Cek GPU
print("GPU Available: ", tf.config.list_physical_devices('GPU'))

# Load dataset
print("Loading dataset...")
df = pd.read_csv('Phising_dataset_predict.csv')

# Preprocessing cepat
df_clean = df.dropna().iloc[:, 1:]
print(f"Dataset shape: {df_clean.shape}")

# Gunakan sample yang reasonable
sample_size = min(800, len(df_clean))
df_sample = df_clean.sample(sample_size, random_state=42) if len(df_clean) > 800 else df_clean
print(f"Using sample size: {len(df_sample)}")

X = df_sample.drop('Phising', axis=1)
y = df_sample['Phising']

# Split data dengan stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# MODEL 2: DNN dengan Regularisasi & Penanganan Overfitting
def create_regularized_dnn(input_dim):
    model = Sequential([
        # Input layer dengan L2 regularization
        Dense(64, activation='relu', input_shape=(input_dim,),
              kernel_regularizer=regularizers.l2(0.001)),
        BatchNormalization(),
        Dropout(0.4),  # Dropout tinggi untuk regularisasi
        
        # Hidden layer 1
        Dense(32, activation='relu', 
              kernel_regularizer=regularizers.l2(0.001)),
        BatchNormalization(),
        Dropout(0.3),
        
        # Hidden layer 2
        Dense(16, activation='relu',
              kernel_regularizer=regularizers.l2(0.001)),
        BatchNormalization(),
        Dropout(0.2),
        
        # Output layer
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )
    
    return model

# Create model
input_dim = X_train_scaled.shape[1]
regularized_model = create_regularized_dnn(input_dim)

print("\n" + "="*60)
print("MODEL 2: DNN dengan Regularisasi & Anti-Overfitting")
print("="*60)
print("\nModel Summary:")
regularized_model.summary()

# Callbacks untuk penanganan overfitting
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=1,
    min_delta=0.001
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=8,
    min_lr=0.0001,
    verbose=1
)

# Train model
print("\nTraining Regularized DNN Model...")
history_reg = regularized_model.fit(
    X_train_scaled, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_val_scaled, y_val),
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# Evaluate
train_loss, train_accuracy, train_precision, train_recall = regularized_model.evaluate(X_train_scaled, y_train, verbose=0)
test_loss, test_accuracy, test_precision, test_recall = regularized_model.evaluate(X_test_scaled, y_test, verbose=0)

print(f"\n{'='*50}")
print("MODEL 2 - EVALUATION RESULTS")
print(f"{'='*50}")
print(f"Training Accuracy:  {train_accuracy:.4f}")
print(f"Test Accuracy:      {test_accuracy:.4f}")
print(f"Training Precision: {train_precision:.4f}")
print(f"Test Precision:     {test_precision:.4f}")
print(f"Training Recall:    {train_recall:.4f}")
print(f"Test Recall:        {test_recall:.4f}")
print(f"Overfitting Gap:    {train_accuracy - test_accuracy:.4f}")

# Predictions
y_pred_proba_reg = regularized_model.predict(X_test_scaled, verbose=0)
y_pred_reg = (y_pred_proba_reg > 0.5).astype(int)

# VISUALIZATION 1: Training History dengan Regularisasi
plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
plt.plot(history_reg.history['accuracy'], 'b-', label='Training Accuracy', linewidth=2, alpha=0.8)
plt.plot(history_reg.history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2, alpha=0.8)
plt.title('Model Accuracy dengan Regularisasi\n(Gap Kecil = Less Overfitting)', fontsize=12, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)
plt.ylim(0.5, 1.0)

plt.subplot(1, 2, 2)
plt.plot(history_reg.history['loss'], 'b-', label='Training Loss', linewidth=2, alpha=0.8)
plt.plot(history_reg.history['val_loss'], 'r-', label='Validation Loss', linewidth=2, alpha=0.8)
plt.title('Model Loss dengan Regularisasi\n(Convergence Stabil)', fontsize=12, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# VISUALIZATION 2: Confusion Matrix Detail
plt.figure(figsize=(16, 6))

plt.subplot(1, 2, 1)
cm_reg = confusion_matrix(y_test, y_pred_reg)
sns.heatmap(cm_reg, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Non-Phishing', 'Phishing'],
            yticklabels=['Non-Phishing', 'Phishing'],
            annot_kws={"size": 12})
plt.title('Confusion Matrix - Regularized DNN', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')

plt.subplot(1, 2, 2)
# Precision-Recall visualization
from sklearn.metrics import precision_recall_curve
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba_reg)
plt.plot(recall, precision, 'g-', linewidth=2)
plt.fill_between(recall, precision, alpha=0.2, color='green')
plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.grid(True, alpha=0.3)
plt.xlim(0, 1)
plt.ylim(0, 1)

plt.tight_layout()
plt.show()

# VISUALIZATION 3: Overfitting Analysis
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
# Learning rate schedule (jika menggunakan ReduceLROnPlateau)
if 'lr' in history_reg.history:
    plt.plot(history_reg.history['lr'], 'purple', linewidth=2)
    plt.title('Learning Rate Schedule', fontsize=12, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.grid(True, alpha=0.3)
    plt.yscale('log')

plt.subplot(1, 3, 2)
# Prediction distribution comparison
plt.hist(y_pred_proba_reg[y_test == 0], bins=20, alpha=0.7, 
         label='Non-Phishing', color='blue', density=True)
plt.hist(y_pred_proba_reg[y_test == 1], bins=20, alpha=0.7, 
         label='Phishing', color='red', density=True)
plt.title('Prediction Distribution\n(Well-Separated = Good Model)', fontsize=12, fontweight='bold')
plt.xlabel('Predicted Probability')
plt.ylabel('Density')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 3)
# ROC Curve
fpr_reg, tpr_reg, _ = roc_curve(y_test, y_pred_proba_reg)
roc_auc_reg = auc(fpr_reg, tpr_reg)

plt.plot(fpr_reg, tpr_reg, color='darkorange', linewidth=2, 
         label=f'ROC (AUC = {roc_auc_reg:.3f})')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
plt.title('ROC Curve', fontsize=12, fontweight='bold')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Print comprehensive results
print(f"\n{'='*60}")
print("MODEL 2 - COMPREHENSIVE ANALYSIS")
print(f"{'='*60}")
print(f"Best Validation Accuracy: {max(history_reg.history['val_accuracy']):.4f}")
print(f"Final Test Accuracy:     {test_accuracy:.4f}")
print(f"ROC AUC Score:          {roc_auc_reg:.4f}")
print(f"Training Epochs:        {len(history_reg.history['loss'])}")
print(f"Early Stopping:         {'Yes' if len(history_reg.history['loss']) < 50 else 'No'}")

# Feature importance dengan regularisasi
print(f"\n{'='*40}")
print("REGULARIZATION TECHNIQUES APPLIED:")
print(f"{'='*40}")
print("✓ L2 Regularization (weight decay)")
print("✓ Dropout Layers (40%, 30%, 20%)")
print("✓ Batch Normalization")
print("✓ Early Stopping")
print("✓ Learning Rate Scheduling")
print("✓ Separate Validation Set")

# Classification report
print(f"\n{'='*40}")
print("DETAILED CLASSIFICATION REPORT")
print(f"{'='*40}")
print(classification_report(y_test, y_pred_reg, target_names=['Non-Phishing', 'Phishing']))