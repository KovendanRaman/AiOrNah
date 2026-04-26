import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

#Setup paths
DATA_DIR = r"C:\Users\koven\Documents\Honours\1st Sem\ACML\Project\data"

print("Loading datasets from disk...")
X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
X_val = np.load(os.path.join(DATA_DIR, "X_val.npy"))
y_val = np.load(os.path.join(DATA_DIR, "y_val.npy"))

#Implement Data Augmentation
print("Setting up Data Augmentation...")
datagen = ImageDataGenerator(
    rotation_range=15,      # Randomly rotate images by up to 15 degrees
    horizontal_flip=True,   # Randomly flip images horizontally
    zoom_range=0.1          # Randomly zoom in/out by 10%
)

datagen.fit(X_train)

#Build the Improved CNN Architecture with Dropout
def create_improved_model():
    model = models.Sequential()
    
    
    model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)))
    model.add(layers.MaxPooling2D((2, 2)))
    
    
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    
    
    model.add(layers.Conv2D(128, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    
    
    model.add(layers.Flatten())
    
    #THE DROPOUT LAYER: Turns off 50% of neurons randomly during training
    model.add(layers.Dropout(0.5)) 
    
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dense(1, activation='sigmoid'))
    
    return model

model = create_improved_model()
model.summary()

#Compile the model
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

#Train the model using the augmented data generator
print("Starting training for Improved Model...")
history = model.fit(datagen.flow(X_train, y_train, batch_size=32),
                    epochs=10, 
                    validation_data=(X_val, y_val))

#Save the improved model
model.save(os.path.join(DATA_DIR, "improved_cnn.keras"))
print("Improved model trained and saved successfully!")