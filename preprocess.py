import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

#Define your paths and parameters
DATA_DIR = r"C:\Users\koven\Documents\Honours\1st Sem\ACML\Project\data" # Update to your extracted path
CATEGORIES = ["Real faces", "Fake faces"]
IMG_SIZE = 128 

def create_dataset():
    data = []
    labels = []
    
    for category in CATEGORIES:
        path = os.path.join(DATA_DIR, category)
        class_num = CATEGORIES.index(category) # 0 for real, 1 for fake
        
        print(f"Loading images from {category}...")
        
        # Limit to first couple thousands
        for img_name in os.listdir(path):
            try:
                img_path = os.path.join(path, img_name)
                
                img_array = cv2.imread(img_path, cv2.IMREAD_COLOR) 
                
                
                resized_array = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
                
                
                normalized_array = resized_array / 255.0
                
                data.append(normalized_array)
                labels.append(class_num)
            except Exception as e:
                
                pass
                
    return np.array(data), np.array(labels)

# Execute the loading function
X, y = create_dataset()
print(f"Total dataset shape: {X.shape}")

#Split the data (Train / Validate / Test)
#Test Data
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

#Training and Validation
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1764, random_state=42)

print(f"Training data: {X_train.shape}")
print(f"Validation data: {X_val.shape}")
print(f"Testing data: {X_test.shape}")
# Add this at the bottom to save the arrays
print("Saving datasets to disk...")
np.save(os.path.join(DATA_DIR, "X_train.npy"), X_train)
np.save(os.path.join(DATA_DIR, "X_val.npy"), X_val)
np.save(os.path.join(DATA_DIR, "X_test.npy"), X_test)
np.save(os.path.join(DATA_DIR, "y_train.npy"), y_train)
np.save(os.path.join(DATA_DIR, "y_val.npy"), y_val)
np.save(os.path.join(DATA_DIR, "y_test.npy"), y_test)
print("Save complete! You can now load these instantly for training.")