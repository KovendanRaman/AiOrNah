import matplotlib.pyplot as plt

# The new history object data from your Improved Model terminal output
epochs = range(1, 11)
acc = [0.5630, 0.6252, 0.6500, 0.6680, 0.6751, 0.6909, 0.6852, 0.6998, 0.7099, 0.7137]
val_acc = [0.6319, 0.6569, 0.6435, 0.6782, 0.6542, 0.6889, 0.6989, 0.6962, 0.7102, 0.7072]
loss = [0.6790, 0.6454, 0.6260, 0.6110, 0.6005, 0.5877, 0.5891, 0.5722, 0.5632, 0.5566]
val_loss = [0.6526, 0.6251, 0.6277, 0.6052, 0.6226, 0.5943, 0.5777, 0.5837, 0.5652, 0.5633]

plt.figure(figsize=(12, 5))

# Plot Accuracy
plt.subplot(1, 2, 1)
plt.plot(epochs, acc, 'b-', label='Training Accuracy')
plt.plot(epochs, val_acc, 'r-', label='Validation Accuracy')
plt.title('Improved Model: Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# Plot Loss
plt.subplot(1, 2, 2)
plt.plot(epochs, loss, 'b-', label='Training Loss')
plt.plot(epochs, val_loss, 'r-', label='Validation Loss')
plt.title('Improved Model: Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig(r"C:\Users\koven\Documents\Honours\1st Sem\ACML\Project\improved_graphs.png")
print("Improved graphs saved successfully!")