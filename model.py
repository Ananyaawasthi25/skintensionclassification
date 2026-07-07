# ==============================
# STEP 1: Import Libraries
# ==============================
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model

# ==============================
# STEP 2: Data Augmentation
# ==============================
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.8, 1.2],
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    "dataset/",
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    subset='training'
)

val_data = datagen.flow_from_directory(
    "dataset/",
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    subset='validation'
)

# ==============================
# STEP 3: Load Pretrained Model
# ==============================
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))

# Freeze base layers
for layer in base_model.layers:
    layer.trainable = False

# ==============================
# STEP 4: Custom Classification Head
# ==============================
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

# ==============================
# STEP 5: Compile Model
# ==============================
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ==============================
# STEP 6: Handle Class Imbalance
# ==============================
class_weights = {0: 1.0, 1: 2.0}  # adjust if needed

# ==============================
# STEP 7: Train Model
# ==============================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10,
    class_weight=class_weights
)

# ==============================
# STEP 8: Evaluate Model
# ==============================
preds = model.predict(val_data)
preds = (preds > 0.5).astype(int)

true_labels = val_data.classes

print("\nClassification Report:")
print(classification_report(true_labels, preds, target_names=["Benign", "Malignant"]))

# ==============================
# STEP 9: Plot Graphs
# ==============================
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.legend()
plt.title("Accuracy")
plt.show()

plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend()
plt.title("Loss")
plt.show()

# ==============================
# STEP 10: Save Model
# ==============================
model.save("skin_model.h5")

print("Model saved successfully!")
