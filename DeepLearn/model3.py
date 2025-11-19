import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc, precision_recall_curve, f1_score, balanced_accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

print("GPU Available: ", tf.config.list_physical_devices('GPU'))

# Load dataset
print("Loading dataset...")
df = pd.read_csv('Phising_dataset_predict.csv')

# Preprocessing
df_clean = df.dropna().iloc[:, 1:]
print(f"Dataset shape: {df_clean.shape}")

# Gunakan sample yang sama untuk konsistensi
sample_size = min(800, len(df_clean))
df_sample = df_clean.sample(sample_size, random_state=42) if len(df_clean) > 800 else df_clean
print(f"Using sample size: {len(df_sample)}")

X = df_sample.drop('Phising', axis=1)
y = df_sample['Phising']

# Analyze class distribution
class_counts = y.value_counts()
print(f"\nClass Distribution:")
print(f"Class 0 (Non-Phishing): {class_counts[0]} samples")
print(f"Class 1 (Phishing):     {class_counts[1]} samples")
print(f"Imbalance Ratio: {class_counts[0]/class_counts[1]:.2f}:1")

# Calculate class weights
total_samples = len(y)
weight_for_0 = total_samples / (2 * class_counts[0])
weight_for_1 = total_samples / (2 * class_counts[1])
class_weights = {0: weight_for_0, 1: weight_for_1}

print(f"\nClass Weights Calculation:")
print(f"Weight for Class 0 (Non-Phishing): {weight_for_0:.4f}")
print(f"Weight for Class 1 (Phishing):     {weight_for_1:.4f}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

print(f"\nData Split:")
print(f"Train: {X_train.shape}")
print(f"Val:   {X_val.shape}")
print(f"Test:  {X_test.shape}")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# MODEL 3: DNN dengan Pembobotan Kelas (Weighted Loss)
def create_weighted_dnn(input_dim):
    model = Sequential([
        Dense(64, activation='relu', input_shape=(input_dim,)),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(16, activation='relu'),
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
weighted_model = create_weighted_dnn(input_dim)

print("\n" + "="*60)
print("MODEL 3: DNN dengan Pembobotan Kelas (Weighted Loss)")
print("="*60)
print("\nModel Summary:")
weighted_model.summary()

# Callbacks
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=1
)

# Train model dengan class weights
print("\nTraining Weighted DNN Model with Class Weights...")
history_weighted = weighted_model.fit(
    X_train_scaled, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_val_scaled, y_val),
    class_weight=class_weights,
    callbacks=[early_stopping],
    verbose=1
)

# Evaluate
train_loss, train_accuracy, train_precision, train_recall = weighted_model.evaluate(X_train_scaled, y_train, verbose=0)
test_loss, test_accuracy, test_precision, test_recall = weighted_model.evaluate(X_test_scaled, y_test, verbose=0)

print(f"\n{'='*50}")
print("MODEL 3 - EVALUATION RESULTS")
print(f"{'='*50}")
print(f"Training Accuracy:   {train_accuracy:.4f}")
print(f"Test Accuracy:       {test_accuracy:.4f}")
print(f"Training Precision: {train_precision:.4f}")
print(f"Test Precision:     {test_precision:.4f}")
print(f"Training Recall:    {train_recall:.4f}")
print(f"Test Recall:        {test_recall:.4f}")
print(f"Overfitting Gap:    {train_accuracy - test_accuracy:.4f}")

# Predictions
y_pred_proba_weighted = weighted_model.predict(X_test_scaled, verbose=0)
y_pred_weighted = (y_pred_proba_weighted > 0.5).astype(int)

# Calculate ROC curve
fpr_weighted, tpr_weighted, _ = roc_curve(y_test, y_pred_proba_weighted)
roc_auc_weighted = auc(fpr_weighted, tpr_weighted)

# Calculate Precision-Recall curve
precision_weighted, recall_weighted, _ = precision_recall_curve(y_test, y_pred_proba_weighted)
pr_auc_weighted = auc(recall_weighted, precision_weighted)

# VISUALIZATION 1: Training History dengan Class Weighting
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
plt.plot(history_weighted.history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
plt.plot(history_weighted.history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
plt.title('Model Accuracy dengan Class Weighting', fontsize=12, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)
plt.ylim(0.5, 1.0)

plt.subplot(2, 2, 2)
plt.plot(history_weighted.history['loss'], 'b-', label='Training Loss', linewidth=2)
plt.plot(history_weighted.history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
plt.title('Model Loss dengan Class Weighting', fontsize=12, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 3)
plt.plot(history_weighted.history['precision'], 'g-', label='Training Precision', linewidth=2)
plt.plot(history_weighted.history['val_precision'], 'orange', label='Validation Precision', linewidth=2)
plt.title('Precision dengan Class Weighting', fontsize=12, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Precision')
plt.legend()
plt.grid(True, alpha=0.3)
plt.ylim(0, 1)

plt.subplot(2, 2, 4)
plt.plot(history_weighted.history['recall'], 'g-', label='Training Recall', linewidth=2)
plt.plot(history_weighted.history['val_recall'], 'orange', label='Validation Recall', linewidth=2)
plt.title('Recall dengan Class Weighting', fontsize=12, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Recall')
plt.legend()
plt.grid(True, alpha=0.3)
plt.ylim(0, 1)

plt.tight_layout()
plt.show()

# VISUALIZATION 2: Confusion Matrix & Performance Curves
plt.figure(figsize=(16, 6))

plt.subplot(1, 2, 1)
cm_weighted = confusion_matrix(y_test, y_pred_weighted)
sns.heatmap(cm_weighted, annot=True, fmt='d', cmap='Greens', 
            xticklabels=['Non-Phishing', 'Phishing'],
            yticklabels=['Non-Phishing', 'Phishing'],
            annot_kws={"size": 12})
plt.title('Confusion Matrix - Weighted DNN', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')

plt.subplot(1, 2, 2)
# ROC Curve
plt.plot(fpr_weighted, tpr_weighted, color='darkorange', linewidth=3, 
         label=f'ROC Curve (AUC = {roc_auc_weighted:.3f})')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Classifier')
plt.title('ROC Curve - Weighted DNN', fontsize=14, fontweight='bold')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(0, 1)
plt.ylim(0, 1)

plt.tight_layout()
plt.show()

# VISUALIZATION 3: Class Weighting Analysis & Results
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
# Class Distribution
classes = ['Non-Phishing\n(Class 0)', 'Phishing\n(Class 1)']
counts = [class_counts[0], class_counts[1]]
weights = [weight_for_0, weight_for_1]

plt.bar(classes, counts, color=['lightblue', 'lightcoral'], alpha=0.7)
plt.title('Class Distribution', fontsize=12, fontweight='bold')
plt.ylabel('Number of Samples')
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for i, v in enumerate(counts):
    plt.text(i, v + 5, str(v), ha='center', va='bottom', fontweight='bold')

plt.subplot(1, 3, 2)
# Class Weights
plt.bar(classes, weights, color=['blue', 'red'], alpha=0.7)
plt.title('Class Weights Applied', fontsize=12, fontweight='bold')
plt.ylabel('Weight Value')
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for i, v in enumerate(weights):
    plt.text(i, v + 0.05, f'{v:.2f}', ha='center', va='bottom', fontweight='bold')

plt.subplot(1, 3, 3)
# Precision-Recall Curve
plt.plot(recall_weighted, precision_weighted, 'purple', linewidth=2, 
         label=f'PR Curve (AUC = {pr_auc_weighted:.3f})')
plt.title('Precision-Recall Curve', fontsize=12, fontweight='bold')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.grid(True, alpha=0.3)
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.legend()

plt.tight_layout()
plt.show()

# Additional Visualization: Performance Metrics
plt.figure(figsize=(10, 6))

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
f1 = f1_score(y_test, y_pred_weighted)
weighted_scores = [test_accuracy, test_precision, test_recall, f1]

colors = ['#2E8B57', '#3CB371', '#66CDAA', '#98FB98']
plt.bar(metrics, weighted_scores, color=colors, alpha=0.8)

plt.title('Performance Metrics - Weighted DNN', fontsize=14, fontweight='bold')
plt.ylabel('Score')
plt.ylim(0, 1)
plt.grid(True, alpha=0.3, axis='y')

# Add value labels
for i, v in enumerate(weighted_scores):
    plt.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()

# Print comprehensive results
print(f"\n{'='*60}")
print("MODEL 3 - COMPREHENSIVE ANALYSIS")
print(f"{'='*60}")
print(f"Best Validation Accuracy: {max(history_weighted.history['val_accuracy']):.4f}")
print(f"Final Test Accuracy:     {test_accuracy:.4f}")
print(f"Test Precision:         {test_precision:.4f}")
print(f"Test Recall:           {test_recall:.4f}")
print(f"ROC AUC Score:         {roc_auc_weighted:.4f}")
print(f"PR AUC Score:          {pr_auc_weighted:.4f}")
print(f"Training Epochs:       {len(history_weighted.history['loss'])}")
print(f"Early Stopping:        {'Yes' if len(history_weighted.history['loss']) < 50 else 'No'}")

print(f"\n{'='*40}")
print("CLASS WEIGHTING TECHNIQUES APPLIED:")
print(f"{'='*40}")
print("✓ Automatic Class Weight Calculation")
print("✓ Weighted Binary Cross-Entropy Loss")
print("✓ Balanced Training (Handling Imbalance)")
print("✓ Focus on Minority Class (Phishing)")
print(f"✓ Class 0 Weight: {weight_for_0:.4f}")
print(f"✓ Class 1 Weight: {weight_for_1:.4f}")

print(f"\n{'='*40}")
print("DETAILED CLASSIFICATION REPORT")
print(f"{'='*40}")
print(classification_report(y_test, y_pred_weighted, target_names=['Non-Phishing', 'Phishing']))

# Performance metrics summary
balanced_acc = balanced_accuracy_score(y_test, y_pred_weighted)

print(f"\n{'='*40}")
print("PERFORMANCE SUMMARY - WEIGHTED DNN")
print(f"{'='*40}")
print(f"Accuracy:          {test_accuracy:.4f}")
print(f"Balanced Accuracy: {balanced_acc:.4f}")
print(f"Precision:        {test_precision:.4f}")
print(f"Recall:           {test_recall:.4f}")
print(f"F1-Score:         {f1:.4f}")
print(f"ROC AUC:          {roc_auc_weighted:.4f}")
print(f"PR AUC:           {pr_auc_weighted:.4f}")

print(f"\n{'='*50}")
print("IMPROVEMENT ANALYSIS")
print(f"{'='*50}")
print("✓ Focus on improving RECALL for phishing detection")
print("✓ Better handling of class imbalance")
print("✓ More balanced precision-recall tradeoff")
print("✓ Automatic weight adjustment for minority class")