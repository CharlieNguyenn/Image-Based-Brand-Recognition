"""
ResNet Brand Classification Training Script
Trains a ResNet model for multi-label brand classification using TensorFlow/Keras.
"""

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

class BrandClassificationDataset:
    """Dataset class for brand classification using TensorFlow."""
    
    def __init__(self, csv_path, images_dir, batch_size=32, shuffle=True, augment=False):
        """
        Args:
            csv_path: Path to the _classes.csv file
            images_dir: Directory containing images
            batch_size: Batch size for data loading
            shuffle: Whether to shuffle the data
            augment: Whether to apply data augmentation
        """
        self.df = pd.read_csv(csv_path)
        self.images_dir = Path(images_dir)
        self.batch_size = batch_size
        self.shuffle = shuffle
        
        # Get class names (all columns except 'filename')
        self.classes = [col for col in self.df.columns if col != 'filename']
        self.num_classes = len(self.classes)
        self.augment = augment
    
    def __len__(self):
        return len(self.df)
    
    def get_dataset(self):
        """Create a tf.data.Dataset."""
        def generator():
            df_shuffled = self.df.sample(frac=1).reset_index(drop=True) if self.shuffle else self.df
            
            for idx in range(len(df_shuffled)):
                row = df_shuffled.iloc[idx]
                filename = row['filename']
                image_path = self.images_dir / filename
                
                try:
                    image = Image.open(image_path).convert('RGB')
                    image = image.resize((224, 224))
                    image_array = np.array(image, dtype=np.float32) / 255.0
                    
                    if self.augment:
                        if np.random.random() > 0.5:
                            image_array = np.fliplr(image_array)
                        if np.random.random() > 0.5:
                            angle = np.random.uniform(-10, 10)
                            pass
                        if np.random.random() > 0.5:
                            image_array = np.clip(image_array * np.random.uniform(0.8, 1.2), 0, 1)
                    
                    labels = row[self.classes].values.astype(np.float32)
                    
                    yield image_array, labels
                except Exception as e:
                    print(f"Error loading {image_path}: {e}")
                    continue
        
        dataset = tf.data.Dataset.from_generator(
            generator,
            output_signature=(
                tf.TensorSpec(shape=(224, 224, 3), dtype=tf.float32),
                tf.TensorSpec(shape=(self.num_classes,), dtype=tf.float32)
            )
        )
        
        dataset = dataset.batch(self.batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset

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

def train_brand_classification():
    """Main training function for brand classification."""
    try:
        policy = keras.mixed_precision.Policy('mixed_float16')
        keras.mixed_precision.set_global_policy(policy)
        print("Using mixed precision training")
    except:
        print("Mixed precision not available, using float32")
    
    print(f"TensorFlow version: {tf.__version__}")
    print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")
        
    base_dir = Path("dataset/Brand Classification.v1i.multiclass")
    train_csv = base_dir / "train" / "_classes.csv"
    val_csv = base_dir / "valid" / "_classes.csv"
    test_csv = base_dir / "test" / "_classes.csv"
    
    train_images_dir = base_dir / "train"
    val_images_dir = base_dir / "valid"
    test_images_dir = base_dir / "test"
    
    train_dataset = BrandClassificationDataset(
        train_csv, train_images_dir, batch_size=32, shuffle=True, augment=True
    )
    val_dataset = BrandClassificationDataset(
        val_csv, val_images_dir, batch_size=32, shuffle=False, augment=False
    )
    test_dataset = BrandClassificationDataset(
        test_csv, test_images_dir, batch_size=32, shuffle=False, augment=False
    )
    
    print(f"Number of classes: {train_dataset.num_classes}")
    print(f"Classes: {train_dataset.classes}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    train_ds = train_dataset.get_dataset()
    val_ds = val_dataset.get_dataset()
    test_ds = test_dataset.get_dataset()
    
    model = create_model(train_dataset.num_classes, pretrained=True)
    
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    print("\nModel Summary:")
    model.summary()
    
    output_dir = Path("runs/brand_classification")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    callbacks_list = [
        callbacks.ModelCheckpoint(
            filepath=str(output_dir / 'best_model.h5'),
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=False,
            mode='min',
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.CSVLogger(str(output_dir / 'training_log.csv'))
    ]
    
    num_epochs = 50
    
    print("\nStarting training...")
    history = model.fit(
        train_ds,
        epochs=num_epochs,
        validation_data=val_ds,
        callbacks=callbacks_list,
        verbose=1
    )
    
    print("\nEvaluating on test set...")
    test_results = model.evaluate(test_ds, verbose=1)
    test_loss = test_results[0]
    test_acc = test_results[1]
    
    print("\nCalculating detailed test metrics...")
    all_preds = []
    all_labels = []
    
    for images, labels in tqdm(test_ds, desc="Predicting"):
        preds = model.predict(images, verbose=0)
        preds_binary = (preds > 0.5).astype(np.float32)
        all_preds.append(preds_binary)
        all_labels.append(labels.numpy())
    
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='micro', zero_division=0
    )
    hamming = hamming_loss(all_labels, all_preds)
    
    print(f"\nTest Results:")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy (Keras): {test_acc:.4f}")
    print(f"Test Accuracy (sklearn): {accuracy:.4f}")
    print(f"Test Precision: {precision:.4f}")
    print(f"Test Recall: {recall:.4f}")
    print(f"Test F1: {f1:.4f}")
    print(f"Test Hamming Loss: {hamming:.4f}")
    
    model.save(str(output_dir / 'final_model.h5'))
    
    import json
    with open(output_dir / 'classes.json', 'w') as f:
        json.dump({
            'classes': train_dataset.classes,
            'num_classes': train_dataset.num_classes
        }, f, indent=2)
    
    print(f"\nModel saved to {output_dir}")
    return model

if __name__ == "__main__":
    print("Starting Brand Classification Training with ResNet (TensorFlow/Keras)...")
    model = train_brand_classification()
    print("\nTraining finished successfully!")
