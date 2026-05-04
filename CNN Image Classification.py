# ==============================
# CNN FOR IMAGE CLASSIFICATION
# ==============================

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10

# 1. LOAD DATA
# CIFAR-10 has 60,000 images (10 classes)
(X_train, y_train), (X_test, y_test) = cifar10.load_data()

# Normalize pixel values (0–255 → 0–1)
X_train, X_test = X_train / 255.0, X_test / 255.0


# 2. BUILD CNN MODEL
# Simple architecture: Conv → Pool → Conv → Pool → Dense
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),  # Feature extraction
    layers.MaxPooling2D(2,2),  # Downsampling
    
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    
    layers.Flatten(),  # Convert 2D → 1D
    layers.Dense(64, activation='relu'),  # Fully connected layer
    layers.Dense(10, activation='softmax')  # Output layer (10 classes)
])


# 3. COMPILE MODEL
# Adam optimizer + categorical loss
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])


# 4. TRAIN MODEL
# Train for few epochs (increase for better accuracy)
model.fit(X_train, y_train, epochs=5,
          validation_data=(X_test, y_test))


# 5. EVALUATE MODEL
# Test performance on unseen data
loss, accuracy = model.evaluate(X_test, y_test)

print("Test Accuracy:", accuracy)
