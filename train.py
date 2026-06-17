import os
import json
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
# Dataset Path
DATASET_PATH = "dataset"
# Parameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 20
# Data Augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=30,
    zoom_range=0.2,
    horizontal_flip=True,
    width_shift_range=0.2,
    height_shift_range=0.2,
    brightness_range=[0.8, 1.2])
val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2)
# Load Data
train_data = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True)
val_data = val_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False)
# Save Class Names
idx_to_class = {
    str(v): k for k, v in train_data.class_indices.items()}
os.makedirs("model", exist_ok=True)
with open("model/class_names.json", "w") as f:
    json.dump(idx_to_class, f, indent=4)
# MobileNetV2 Base Model
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3))
# Fine Tuning
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False
# Custom Classification Head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu')(x)
x = Dropout(0.5)(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(
    train_data.num_classes,
    activation='softmax'
)(x)
model = Model(
    inputs=base_model.input,
    outputs=predictions)
# Compile
model.compile(
    optimizer=Adam(learning_rate=0.00001),
    loss='categorical_crossentropy',
    metrics=['accuracy'])
# Callbacks
checkpoint = ModelCheckpoint(
    "model/food_model.keras",
    monitor='val_accuracy',
    save_best_only=True,
    mode='max')
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=2,
    min_lr=1e-7)
# Train
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[
        checkpoint,
        early_stop,
        reduce_lr ])
print("Model training completed successfully!")