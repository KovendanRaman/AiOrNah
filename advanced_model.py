import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 1. Setup paths
DATA_DIR = r"C:\Users\koven\Documents\Honours\1st Sem\ACML\Project\data"

print("Loading datasets from disk...")
X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
X_val = np.load(os.path.join(DATA_DIR, "X_val.npy"))
y_val = np.load(os.path.join(DATA_DIR, "y_val.npy"))

# 2. Data Augmentation 
datagen = ImageDataGenerator(
    rotation_range=15,      
    horizontal_flip=True,   
    zoom_range=0.1          
)
datagen.fit(X_train)

# 3. Build the Advanced CNN Architecture
def create_advanced_model():
    model = models.Sequential()
    
   
    model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    
    
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    
    
    model.add(layers.Conv2D(128, (3, 3), activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    
    
    model.add(layers.Conv2D(256, (3, 3), activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    
    
    model.add(layers.Flatten())
    

    model.add(layers.Dropout(0.4)) 
    
    
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.Dense(1, activation='sigmoid'))
    
    return model

model = create_advanced_model()

# 4. Compile the model
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# 5. Setup Smart Callbacks
# If validation accuracy doesn't improve for 2 epochs, cut the learning rate in half
lr_reduction = callbacks.ReduceLROnPlateau(monitor='val_accuracy', patience=2, verbose=1, factor=0.5, min_lr=0.00001)

# If validation accuracy doesn't improve for 5 epochs, stop training early and restore the best weights
early_stopping = callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True, verbose=1)

# 6. Train the model 
print("Starting training for Advanced Model...")
history = model.fit(datagen.flow(X_train, y_train, batch_size=32),
                    epochs=20, 
                    validation_data=(X_val, y_val),
                    callbacks=[lr_reduction, early_stopping])

# 7. Save the advanced model
model.save(os.path.join(DATA_DIR, "advanced_cnn.keras"))
print("Advanced model trained and saved successfully!")