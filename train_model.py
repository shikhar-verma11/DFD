import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import Xception
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import os

# =========================
# CHECK TENSORFLOW
# =========================
print("TensorFlow Version:", tf.__version__)
print("GPUs Available:", tf.config.list_physical_devices('GPU'))

# =========================
# DATASET PATH
# =========================
dataset_path = "datasets/train"

# =========================
# IMAGE SETTINGS
# =========================
img_height, img_width = 128, 128
batch_size = 8

# =========================
# DATA AUGMENTATION
# =========================
datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=0.2
)

# =========================
# TRAIN DATA
# =========================
train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary',
    subset='training'
)

# =========================
# VALIDATION DATA
# =========================
val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary',
    subset='validation'
)

# =========================
# LOAD XCEPTION MODEL
# =========================
base_model = Xception(
    weights='imagenet',
    include_top=False,
    input_shape=(img_height, img_width, 3)
)

# Freeze pretrained layers
base_model.trainable = False

# =========================
# BUILD MODEL
# =========================
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

# =========================
# COMPILE MODEL
# =========================
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# =========================
# EARLY STOPPING
# =========================
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=2,
    restore_best_weights=True
)

# =========================
# CREATE MODELS FOLDER
# =========================
os.makedirs("models", exist_ok=True)

# =========================
# TRAIN MODEL
# =========================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=2,
    callbacks=[early_stopping],
    verbose=1
)

# =========================
# SAVE MODEL
# =========================
model.save("models/new_deepfake_detector.h5")

print("===================================")
print("Training Complete!")
print("Model saved at:")
print("models/new_deepfake_detector.h5")
print("===================================")