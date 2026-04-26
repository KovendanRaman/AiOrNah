import matplotlib.pyplot as plt

# Data from your Advanced Model terminal output
epochs = range(1, 21)
acc = [0.6219, 0.6628, 0.6855, 0.7064, 0.7229, 0.7339, 0.7542, 0.7689, 0.7732, 0.7883, 0.7975, 0.8189, 0.8327, 0.8372, 0.8484, 0.8473, 0.8653, 0.8665, 0.8669, 0.8687]
val_acc = [0.5692, 0.6225, 0.5278, 0.6872, 0.6639, 0.5012, 0.7356, 0.7489, 0.7653, 0.7076, 0.7636, 0.8006, 0.6839, 0.7936, 0.8093, 0.8126, 0.8126, 0.8356, 0.8336, 0.7739]
loss = [0.6876, 0.6141, 0.5931, 0.5693, 0.5528, 0.5325, 0.5017, 0.4839, 0.4733, 0.4538, 0.4370, 0.4034, 0.3784, 0.3690, 0.3484, 0.3393, 0.3190, 0.3113, 0.3052, 0.3014]
val_loss = [0.6870, 0.6593, 0.7433, 0.6068, 0.6287, 1.1634, 0.5288, 0.5156, 0.4960, 0.5732, 0.4930, 0.4243, 0.6527, 0.4310, 0.4224, 0.3998, 0.4079, 0.3750, 0.3639, 0.4993]

plt.figure(figsize=(14, 6))

# Plot Accuracy
plt.subplot(1, 2, 1)
plt.plot(epochs, acc, 'b-o', label='Training Accuracy', markersize=4)
plt.plot(epochs, val_acc, 'r-o', label='Validation Accuracy', markersize=4)
plt.title('Advanced Model: Training & Validation Accuracy', fontsize=12)
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

# Plot Loss
plt.subplot(1, 2, 2)
plt.plot(epochs, loss, 'b-o', label='Training Loss', markersize=4)
plt.plot(epochs, val_loss, 'r-o', label='Validation Loss', markersize=4)
plt.title('Advanced Model: Training & Validation Loss', fontsize=12)
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

plt.tight_layout()
plt.savefig("advanced_model_graphs.png", dpi=300)
plt.show()
print("Graphs saved as advanced_model_graphs.png")