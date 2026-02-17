# Image-Based Brand Recognition

This project trains three models for image-based brand recognition:
1. **Object Detection** using YOLOv11
2. **Brand Classification** using ResNet
3. **Context Classification** using ResNet

## Dataset Structure

The project uses three datasets:
- `dataset/Object Detection.v1i.yolov11/` - YOLO format object detection dataset
- `dataset/Brand Classification.v1i.multiclass/` - Multi-label brand classification dataset
- `dataset/Setup Context Classification.v1i.multiclass/` - Multi-label context classification dataset

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Training

### Train All Models

To train all three models sequentially:
```bash
python train_all.py
```

### Train Individual Models

#### 1. Object Detection (YOLOv11)
```bash
python train_object_detection.py
```

This will:
- Train a YOLOv11 model on the object detection dataset
- Save checkpoints and best model to `runs/detect/yolov11_object_detection/`
- The model detects 7 classes: Banner, Beer-barrel, Beer-bottle, Beer-glass, Billboard, Person, Poster

**Note:** You can modify the model size in `train_object_detection.py`:
- `yolo11n.pt` - Nano (fastest, smallest)
- `yolo11s.pt` - Small
- `yolo11m.pt` - Medium (recommended for better accuracy)
- `yolo11l.pt` - Large
- `yolo11x.pt` - Extra Large (best accuracy, slowest)

#### 2. Brand Classification (ResNet)
```bash
python train_brand_classification.py
```

This will:
- Train a ResNet50 model for multi-label brand classification using TensorFlow/Keras
- Save the best model to `runs/brand_classification/best_model.h5`
- Save class information to `runs/brand_classification/classes.json`
- Classify 8 brand classes: Bia-Viet, Bivina, Edelweiss, Heineken, Larue, Strongbow, Tiger, Unlabeled

#### 3. Context Classification (ResNet)
```bash
python train_context_classification.py
```

This will:
- Train a ResNet50 model for multi-label context classification using TensorFlow/Keras
- Save the best model to `runs/context_classification/best_model.h5`
- Save class information to `runs/context_classification/classes.json`
- Classify 5 context classes: Bar, Grocery-store, Other, Restaurant, Supermarket

### Training Options

Train specific tasks:
```bash
# Train only object detection
python train_all.py --task detection

# Train only brand classification
python train_all.py --task brand

# Train only context classification
python train_all.py --task context

# Train all except object detection
python train_all.py --skip-detection
```

## Model Outputs

### Object Detection
- **Location:** `runs/detect/yolov11_object_detection/`
- **Best model:** `runs/detect/yolov11_object_detection/weights/best.pt`
- **Training plots:** Available in the run directory

### Brand Classification
- **Location:** `runs/brand_classification/`
- **Best model:** `runs/brand_classification/best_model.h5`
- **Final model:** `runs/brand_classification/final_model.h5`
- **Class info:** `runs/brand_classification/classes.json`
- **Training log:** `runs/brand_classification/training_log.csv`

### Context Classification
- **Location:** `runs/context_classification/`
- **Best model:** `runs/context_classification/best_model.h5`
- **Final model:** `runs/context_classification/final_model.h5`
- **Class info:** `runs/context_classification/classes.json`
- **Training log:** `runs/context_classification/training_log.csv`

## Training Parameters

### Object Detection (YOLOv11)
- Epochs: 100
- Image size: 640x640
- Batch size: 16 (adjust based on GPU memory)
- Early stopping patience: 50 epochs

### Classification Models (ResNet - TensorFlow/Keras)
- Framework: TensorFlow/Keras
- Epochs: 50
- Image size: 224x224
- Batch size: 32
- Learning rate: 0.001 (with ReduceLROnPlateau scheduler)
- Early stopping patience: 10 epochs
- Loss function: binary_crossentropy (for multi-label classification)
- Mixed precision training: Enabled (if supported)

## Requirements

- Python 3.8+
- TensorFlow 2.13+ (for ResNet classification models)
- PyTorch 2.0+ (for YOLOv11 object detection)
- CUDA-capable GPU (recommended for faster training)
- See `requirements.txt` for full list of dependencies

**Note:** Both TensorFlow and PyTorch are included because:
- YOLOv11 (object detection) requires PyTorch
- ResNet classification models use TensorFlow/Keras

## Notes

- The classification models use multi-label classification (binary_crossentropy) since images can have multiple labels
- All models use data augmentation during training
- TensorFlow/Keras models are saved in H5 format with class information in JSON files
- Training logs are saved as CSV files for analysis
- Training progress is displayed with progress bars and metrics
- Mixed precision training is enabled for TensorFlow models to speed up training on compatible GPUs

### Example Output Images
After running the app and uploading images, processed results are saved to:
- `static/results/`
  
Some sample outputs (already generated) are:
- Original uploads:
<img width="900" height="600" alt="image" src="https://github.com/user-attachments/assets/a7a9d5af-5111-4597-a352-f4f2180f720a" />
- Corresponding processed results:
<img width="900" height="600" alt="image" src="https://github.com/user-attachments/assets/3bc23e58-1ad9-481d-9536-932d38b74bcd" />

