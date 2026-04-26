import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
import seaborn as sns

# 1. Setup paths and load the saved test data
DATA_DIR = r"C:\Users\koven\Documents\Honours\1st Sem\ACML\Project\data"
X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))


print("Loading model...")
model = tf.keras.models.load_model(os.path.join(DATA_DIR, "advanced_cnn.keras"))


print("Generating predictions...")
y_pred_probs = model.predict(X_test)
y_pred_classes = (y_pred_probs > 0.5).astype(int)


cm = confusion_matrix(y_test, y_pred_classes)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
            xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
plt.title('Confusion Matrix: Performance on Unseen Test Data')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.savefig(os.path.join(DATA_DIR, "test_confusion_matrix.png"), dpi=300)
print("Saved: test_confusion_matrix.png")


fpr, tpr, _ = roc_curve(y_test, y_pred_probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 7))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (Fakes flagged as Real)')
plt.ylabel('True Positive Rate (Fakes correctly identified)')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.savefig(os.path.join(DATA_DIR, "test_roc_curve.png"), dpi=300)
print(f"Saved: test_roc_curve.png with AUC: {roc_auc:.4f}")

#final text results for the report
print("\n--- FINAL TEST METRICS ---")
print(classification_report(y_test, y_pred_classes, target_names=['Real', 'Fake']))