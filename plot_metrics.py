import matplotlib.pyplot as plt
import numpy as np

# Simulate the history object from your terminal output for quick plotting
epochs = range(1, 11)
acc = [0.6044, 0.6875, 0.7227, 0.7672, 0.8167, 0.8748, 0.9251, 0.9646, 0.9801, 0.9871]
val_acc = [0.6566, 0.6866, 0.6976, 0.7039, 0.7042, 0.7169, 0.7059, 0.7066, 0.6966, 0.7109]
loss = [0.6649, 0.5892, 0.5445, 0.4801, 0.3958, 0.2890, 0.1825, 0.1003, 0.0613, 0.0418]
val_loss = [0.6372, 0.5943, 0.5893, 0.6075, 0.6360, 0.7096, 0.9079, 1.2069, 1.4073, 1.7554]

plt.figure(figsize=(12, 5))

# Plot Accuracy
plt.subplot(1, 2, 1)
plt.plot(epochs, acc, 'b-', label='Training Accuracy')
plt.plot(epochs, val_acc, 'r-', label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# Plot Loss
plt.subplot(1, 2, 2)
plt.plot(epochs, loss, 'b-', label='Training Loss')
plt.plot(epochs, val_loss, 'r-', label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig(r"C:\Users\koven\Documents\Honours\1st Sem\ACML\Project\baseline_graphs.png")
print("Graphs saved successfully!")