"""
YOLOv11 Object Detection Training Script
Trains a YOLOv11 model on the object detection dataset.
"""

from ultralytics import YOLO
import os
from pathlib import Path

def train_yolov11():
    """
    Train YOLOv11 model for object detection.
    """
    dataset_path = Path("dataset/Object Detection.v1i.yolov11")
    data_yaml = dataset_path / "data.yaml"
    
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset not found at {data_yaml}")
    
    model = YOLO('yolo11n.pt')
    
    results = model.train(
        data=str(data_yaml),
        epochs=100,
        imgsz=640,
        batch=16,
        name='yolov11_object_detection',
        patience=50,
        save=True,
        save_period=10,
        val=True,
        plots=True,
        device=None,
        workers=8,
        project='runs/detect',
    )
    
    print(f"\nTraining completed!")
    print(f"Best model saved at: {results.save_dir}")
    
    metrics = model.val()
    print(f"\nValidation Results:")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    
    return model, results

if __name__ == "__main__":
    print("Starting YOLOv11 Object Detection Training...")
    model, results = train_yolov11()
    print("\nTraining finished successfully!")
