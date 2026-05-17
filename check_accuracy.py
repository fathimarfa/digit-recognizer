# check_accuracy.py
import numpy as np
from tensorflow import keras

# Load saved model
model = keras.models.load_model("model/digital_model.h5")

# Load test data
(_, _), (x_test, y_test) = keras.datasets.mnist.load_data()

# Preprocess (same as training)
x_test = x_test.astype("float32") / 255.0
x_test = x_test.reshape(-1, 28, 28, 1)

# Evaluate
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")
print(f"Test Loss     : {test_loss:.4f}")