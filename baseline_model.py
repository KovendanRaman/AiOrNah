import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

#Setup paths
DATA_DIR = r"C:\Users\koven\Documents\Honours\1st Sem\ACML\Project\data"

print("Loading datasets from disk...")
X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
X_val = np.load(os.path.join(DATA_DIR, "X_val.npy"))
y_val = np.load(os.path.join(DATA_DIR, "y_val.npy"))

print(f"Training data loaded: {X_train.shape}")

#Build the Baseline CNN Architecture
def create_baseline_model():
    model = models.Sequential()
    
    
    model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)))
    model.add(layers.MaxPooling2D((2, 2)))
    
    
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    
    # Flatten and Dense Layers for Classification
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dense(1, activation='sigmoid')) # Binary output: 0 (Real) or 1 (Fake)
    
    return model

model = create_baseline_model()
model.summary()

# 3. Compile the model
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# 4. Train the model
print("Starting training...")
history = model.fit(X_train, y_train, 
                    epochs=10, 
                    batch_size=32,
                    validation_data=(X_val, y_val))

# 5. Save the baseline model
model.save(os.path.join(DATA_DIR, "baseline_cnn.keras"))
print("Baseline model trained and saved successfully!")