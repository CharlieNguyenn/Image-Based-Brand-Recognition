import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import ResNet50
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import os
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, hamming_loss

def load_dataset(
    csv_path,
    images_dir,
    batch_size=32,
    shuffle=True,
    image_size=(224, 224)
):
    
    df = pd.read_csv(csv_path)
    
    classes = [col for col in df.columns if col != "filename"]
    num_classes = len(classes)

    image_paths = [
        str(Path(images_dir) / fname)
        for fname in df["filename"].values
    ]

    labels = df[classes].values.astype("float32")

    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))

    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(df))

    def preprocess_image(image_path, label):
        image = tf.io.read_file(image_path)
        image = tf.image.decode_jpeg(image, channels=3)
            
        image = tf.image.resize(image, image_size)

        image = tf.cast(image, tf.float32) / 255.0

        return image, label

    dataset = dataset.map(
        preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset, classes, num_classes

def create_model(num_classes, pretrained=True):
    """Create ResNet model for multi-label classification."""
    base_model = ResNet50(
        weights='imagenet' if pretrained else None,
        include_top=False,
        input_shape=(224, 224, 3)
    )
    
    base_model.trainable = True
    
    inputs = keras.Input(shape=(224, 224, 3))
    x = base_model(inputs, training=True)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='sigmoid')(x)
    
    model = keras.Model(inputs, outputs)
    return model

def train_model(
    model,
    train_ds,
    val_ds,
    output_dir,
    epochs=50
):
    """Train model with callbacks. Return trained model + history."""

    # ===== Callbacks =====
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    callbacks_list = [
        callbacks.ModelCheckpoint(
            filepath=str(output_dir / "best_model.h5"),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.CSVLogger(str(output_dir / "training_log.csv"))
    ]

    # ===== Training =====
    print("\nStarting training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks_list,
        verbose=1
    )

    # Save final model (after restore_best_weights)
    model.save(str(output_dir / "final_model.h5"))

    print(f"\nTraining finished. Models saved to {output_dir}")

    return model, history

def evaluate_model(model, test_ds):
    """Evaluate model on test set with detailed metrics."""

    print("\nEvaluating on test set (Keras)...")
    test_loss, test_acc = model.evaluate(test_ds, verbose=1)

    print("\nCalculating detailed test metrics (sklearn)...")
    all_preds = []
    all_labels = []

    for images, labels in tqdm(test_ds, desc="Predicting"):
        preds = model.predict(images, verbose=0)
        preds_binary = (preds > 0.5).astype("float32")

        all_preds.append(preds_binary)
        all_labels.append(labels.numpy())

    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)

    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average="micro",
        zero_division=0
    )
    hamming = hamming_loss(all_labels, all_preds)

    results = {
        "test_loss": float(test_loss),
        "test_acc_keras": float(test_acc),
        "test_acc_sklearn": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "hamming_loss": float(hamming),
    }

    print("\nTest Results:")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

    return results
