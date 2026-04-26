import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# 1. Reconstruct the Confusion Matrix from your results
# Class 0 (Real): 1512 total. Recall 0.86 -> 1300 correct. 212 incorrect.
# Class 1 (Fake): 1488 total. Recall 0.79 -> 1175 correct. 313 incorrect.
cm_data = np.array([[1300, 212], 
                    [313, 1175]])

# 2. Classification Report Data
metrics_data = {
    'Metric': ['Precision', 'Recall', 'F1-Score', 'Precision', 'Recall', 'F1-Score'],
    'Class': ['Real (0)', 'Real (0)', 'Real (0)', 'Fake (1)', 'Fake (1)', 'Fake (1)'],
    'Score': [0.81, 0.86, 0.83, 0.85, 0.79, 0.82]
}
df_metrics = pd.DataFrame(metrics_data)

# --- Plot 1: Final Confusion Matrix ---
plt.figure(figsize=(7, 6))
sns.heatmap(cm_data, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Predicted Real', 'Predicted Fake'], 
            yticklabels=['Actual Real', 'Actual Fake'])
plt.title('Final Test Set: Confusion Matrix\n(Accuracy: 0.83)', fontsize=14)
plt.savefig('final_test_confusion_matrix.png', dpi=300)
print("Saved: final_test_confusion_matrix.png")

# --- Plot 2: Classification Metrics Bar Chart ---
plt.figure(figsize=(8, 6))
ax = sns.barplot(x='Metric', y='Score', hue='Class', data=df_metrics, palette='viridis')
plt.ylim(0, 1.0)
plt.title('Classification Metrics by Category', fontsize=14)
plt.ylabel('Score (0.0 - 1.0)')

# Add score labels on top of bars
for p in ax.patches:
    ax.annotate(format(p.get_height(), '.2f'), 
                (p.get_x() + p.get_width() / 2., p.get_height()), 
                ha = 'center', va = 'center', 
                xytext = (0, 9), 
                textcoords = 'offset points')

plt.savefig('final_test_metrics_bar.png', dpi=300)
print("Saved: final_test_metrics_bar.png")

# --- Final Stats Summary ---
print("\nVisualization complete. AUC recorded: 0.9116")