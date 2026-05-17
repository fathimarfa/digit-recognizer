#import libraries
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
import os
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


#load data MNIST dataset

print("Loading MNIST dataset...")

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print(f"Training images: {x_train.shape}")   # (60000, 28, 28)
print(f"Testing images : {x_test.shape}")    # (10000, 28, 28)

#preprocess  the data

print("\nPreprocessing data...")

# Normalize pixel values from 0-255 to 0-1
# It Makes training faster and more stable
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Reshape to add channel dimension (28,28) → (28,28,1)
# CNN expects 3D input: height, width, channels
x_train = x_train.reshape(-1, 28, 28, 1)
x_test  = x_test.reshape(-1, 28, 28, 1)

print(f"Training images after preprocessing: {x_train.shape}")
print(f"Testing images after preprocessing : {x_test.shape}")

#Build the CNN model

print("\nBuilding the CNN model...")

model=keras.Sequential([

    # --- Convolutional Layer 1 ---
    # Learns basic patterns like edges, curves and textures
    layers.Conv2D(filters=32, kernel_size=(3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D(pool_size=(2,2)),  # Reduces spatial dimensions by half (14x14)
    # --- Convolutional Layer 2 ---
    # Learns more complex features by combining patterns from the first layer
    layers.Conv2D(filters=64, kernel_size=(3,3), activation='relu'),
    layers.MaxPooling2D(pool_size=(2,2)),  # Further reduces dimensions (7x7)
    # --- Flatten Layer ---
    layers.Flatten(),  # Converts 3D feature maps to 1D vector (7*7*64 = 3136)  
    # --- Fully Connected Layer ---
    # Combines all features to make final predictions
    layers.Dense(128, activation='relu'),  # Learns complex combinations of features 
    layers.Dropout(0.5),  # Regularization to prevent overfitting
    layers.Dense(10, activation='softmax')  # Output layer with 10 classes 

])

#print model summary
model.summary()

#compile the model
print("\nCompiling the model...")
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy']
)

#train the model

print("\nTraining the model...")

history = model.fit(x_train, y_train, epochs=10, batch_size=64, validation_split=0.1,verbose=1)

#evaluate the model

print("\nEvaluating the model on test data...")

test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Test accuracy: {test_acc*100:.2f}%")
print(f"Test loss: {test_loss:.4f}")

#Save the model

print("\nSaving the model...")
os.makedirs("model", exist_ok=True)  # Create a directory to save the model
model.save("model/digital_model.h5")
print("Model saved successfully at 'model/digital_model.h5'")

#Plot training history

print("\nGenerating training history...")
plt.figure(figsize=(12, 4))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig("model/training_history.png")  # Save the plot as an image file
plt.show()

print("Training history saved to 'model/training_history.png'")

# Get predictions
y_pred = model.predict(x_test)
y_pred_classes = np.argmax(y_pred, axis=1)

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred_classes)

# Plot confusion matrix
import matplotlib.pyplot as plt

plt.figure(figsize=(8,8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap='Blues', values_format='d')
plt.title("Confusion Matrix - Digit Recognizer")

plt.savefig("model/confusion_matrix.png")
plt.show()