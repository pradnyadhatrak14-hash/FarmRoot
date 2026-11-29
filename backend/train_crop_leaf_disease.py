"""
Crop Leaf Disease Detection Model Training Script
Based on DenseNet121 Transfer Learning
"""

import os
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.regularizers import l1, l2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, Flatten, Dropout, GlobalAveragePooling2D, AveragePooling2D, MaxPooling2D, BatchNormalization
from tensorflow.keras.applications import DenseNet121, EfficientNetB4, Xception, VGG16, VGG19
import numpy as np
import itertools
from sklearn.metrics import classification_report, confusion_matrix

print("🚀 Crop Leaf Disease Detection Model Training")
print("=" * 60)

# Configuration
TRAIN_DIR = './crop_leaf_dataset/train'       # Your training folder
VAL_DIR = './crop_leaf_dataset/val'           # Your validation folder
IMG_SIZE = (256, 256)
BATCH_SIZE = 32
EPOCHS = 10
MODEL_SAVE_PATH = 'backend/models/crop_leaf_disease_model.h5'

25
# Check if dataset exists
if not os.path.exists(TRAIN_DIR):
    print(f"❌ Error: Training dataset not found at {TRAIN_DIR}")
    exit(1)

if not os.path.exists(VAL_DIR):
    print(f"❌ Error: Validation dataset not found at {VAL_DIR}")
    exit(1)

print(f"✅ Found training data: {TRAIN_DIR}")
print(f"✅ Found validation data: {VAL_DIR}")

# Load training data
print("\n📊 Loading training data...")
train_data = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels='inferred',
    label_mode='categorical',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=123
)

# Get class names BEFORE normalization
class_names = train_data.class_names
num_classes = len(class_names)

print(f"\n✅ Found {num_classes} classes:")
for i, name in enumerate(class_names):
    print(f"  {i+1}. {name}")

# Normalize training data
train_data = train_data.map(lambda x, y: (x / 255.0, y))

# Load validation data
print("\n📊 Loading validation data...")
val_data = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    labels='inferred',
    label_mode='categorical',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    seed=123
)

# Normalize validation data
val_data = val_data.map(lambda x, y: (x / 255.0, y))

print(f"\n✅ Dataset loaded successfully!")
print(f"Number of classes: {num_classes}")
print(f"Classes: {', '.join(class_names)}")

# Display sample images
print("\n🖼️  Displaying sample images...")
plt.figure(figsize=(15, 10))
for images, labels in train_data.take(1):
    for i in range(min(6, len(images))):
        ax = plt.subplot(2, 3, i + 1)
        plt.imshow(images[i].numpy())
        plt.title(class_names[tf.argmax(labels[i]).numpy()])
        plt.axis("off")
plt.tight_layout()
plt.savefig('sample_images.png')
print("✅ Sample images saved to sample_images.png")

# Build model using DenseNet121
print("\n🏗️  Building DenseNet121 model...")

conv_base = DenseNet121(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    pooling='avg'
)

# Freeze the base model
conv_base.trainable = False

# Build the full model
model = Sequential([
    conv_base,
    BatchNormalization(),
    Dense(256, activation='relu'),
    Dropout(0.35),
    BatchNormalization(),
    Dense(120, activation='relu'),
    Dense(num_classes, activation='softmax')
], name='CropLeafDiseaseModel')

# Compile the model
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Model summary
print("\n📋 Model Summary:")
model.summary()

# Callbacks
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        MODEL_SAVE_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# Train the model
print(f"\n🚀 Training model for {EPOCHS} epochs...")
print("This may take a while...")

history = model.fit(
    train_data,
    epochs=EPOCHS,
    validation_data=val_data,
    callbacks=callbacks,
    steps_per_epoch=2,
    validation_steps=1
)

# Evaluate the model
print("\n📊 Evaluating model on validation data...")
evaluation = model.evaluate(val_data)

print("\n" + "=" * 60)
print("✅ TRAINING COMPLETE!")
print("=" * 60)
print(f"Validation Loss: {evaluation[0]:.4f}")
print(f"Validation Accuracy: {evaluation[1]:.4f} ({evaluation[1]*100:.2f}%)")
print(f"\nModel saved to: {MODEL_SAVE_PATH}")

# Save class names
import json
class_info = {
    'class_names': class_names,
    'num_classes': num_classes,
    'image_size': IMG_SIZE,
    'model_type': 'DenseNet121'
}

with open('backend/models/class_info.json', 'w') as f:
    json.dump(class_info, f, indent=2)

print(f"Class info saved to: backend/models/class_info.json")

# Plot training history
print("\n📈 Generating training plots...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# Accuracy plot
ax1.plot(history.history['accuracy'], label='Training Accuracy')
ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
ax1.set_title('Model Accuracy')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()
ax1.grid(True)

# Loss plot
ax2.plot(history.history['loss'], label='Training Loss')
ax2.plot(history.history['val_loss'], label='Validation Loss')
ax2.set_title('Model Loss')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('training_history.png')
print("✅ Training plots saved to training_history.png")

print("\n📊 Generating Confusion Matrix and Classification Report...")
# Predict on validation data
y_pred = []
y_true = []
print("Evaluating predictions, please wait...")
for images, labels in val_data.take(2):
    preds = model.predict(images, verbose=0)
    y_pred.extend(tf.argmax(preds, axis=1).numpy())
    if len(labels.shape) > 1:
        y_true.extend(tf.argmax(labels, axis=1).numpy())
    else:
        y_true.extend(labels.numpy())

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.colorbar()
tick_marks = np.arange(len(class_names))
plt.xticks(tick_marks, class_names, rotation=90)
plt.yticks(tick_marks, class_names)

thresh = cm.max() / 2.
for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
    plt.text(j, i, format(cm[i, j], 'd'),
             horizontalalignment="center",
             color="white" if cm[i, j] > thresh else "black")

plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
print("✅ Confusion matrix saved to confusion_matrix.png")

# Classification Report
print("\n📝 Classification Report:")
cr = classification_report(y_true, y_pred, target_names=class_names)
print(cr)
with open('classification_report.txt', 'w', encoding='utf-8') as f:
    f.write('Classification Report:\n\n')
    f.write(cr)

print("\n🎉 All done! Your model is ready to use.")
print("\nNext steps:")
print("1. Update backend/disease_api_template.py to use this model")
print("2. Run the API: python backend/disease_api_template.py")
print("3. Test with your frontend")
