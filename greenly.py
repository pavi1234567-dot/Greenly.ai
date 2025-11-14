import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import os
import json

# --- Configuration ---
# TODO: Adjust these paths and parameters for your specific dataset and needs.

DATASET_DIR = 'dataset'

# 2. MODEL & IMAGE PARAMETERS:
IMAGE_WIDTH = 224
IMAGE_HEIGHT = 224
BATCH_SIZE = 32
EPOCHS = 15 # Start with 15-20 and increase if needed.

# 3. OUTPUT FILENAME:
#    This will be the name of your trained model file.
SAVED_MODEL_NAME = 'greenly.h5'


def build_and_train_model():
    """
    Loads image data, builds a model using transfer learning,
    trains it, and saves the final model.
    """
    if not os.path.exists(DATASET_DIR) or not os.listdir(DATASET_DIR):
        print(f"Error: Dataset directory '{DATASET_DIR}' not found or is empty.")
        print("Please create it and place your labeled image subfolders inside.")
        return

    # --- 1. Load and Preprocess Data ---
    # Use ImageDataGenerator for data augmentation, which helps prevent overfitting
    # by creating modified versions of your images (rotating, zooming, etc.).
    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2, # Use 20% of the data for validation
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    print("Loading training data...")
    train_generator = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMAGE_WIDTH, IMAGE_HEIGHT),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )

    print("Loading validation data...")
    validation_generator = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMAGE_WIDTH, IMAGE_HEIGHT),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )
    
    # Get the number of classes (i.e., the number of subfolders)
    num_classes = len(train_generator.class_indices)
    class_names = list(train_generator.class_indices.keys())
    print(f"\nFound {num_classes} classes (categories): {class_names}\n")

    # Save the class indices map to a JSON file. This is crucial for the
    # prediction script to map the model's output index back to a class name.
    class_indices_path = 'class_indices.json'
    with open(class_indices_path, 'w') as f:
        json.dump(train_generator.class_indices, f)
    print(f"Saved class indices to '{class_indices_path}'")


    # --- 2. Build the Model using Transfer Learning ---
    # We use a pre-trained model (MobileNetV2) as a base. This is much more
    # effective than training a model from scratch, especially with smaller datasets.
    base_model = MobileNetV2(
        input_shape=(IMAGE_WIDTH, IMAGE_HEIGHT, 3),
        include_top=False, # We don't need the final classification layer from MobileNetV2
        weights='imagenet'
    )

    # Freeze the base model layers so they are not re-trained.
    base_model.trainable = False

    # Create our new model on top of the base model
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.5), # Dropout helps prevent overfitting
        layers.Dense(num_classes, activation='softmax') # The final layer has one neuron per class
    ])

    # --- 3. Compile the Model ---
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()


    # --- 4. Train the Model ---
    print("\nStarting model training...")
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator
    )


    # --- 5. Save the Trained Model ---
    print(f"\nTraining complete. Saving model to '{SAVED_MODEL_NAME}'...")
    model.save(SAVED_MODEL_NAME)
    print("Model saved successfully!")
    
    # --- 6. (Optional) Plot Training History ---
    plot_training_history(history)


def plot_training_history(history):
    """Plots the accuracy and loss curves for training and validation."""
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']

    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    
    plt.savefig('training_history.png')
    print("Saved training history plot to 'training_history.png'")
    # plt.show()


if __name__ == '__main__':
    # Before running, ensure you have the required libraries:
    # pip install tensorflow matplotlib
    build_and_train_model()