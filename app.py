import os
import time
import json
import numpy as np
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from PIL import Image, ImageDraw, ImageFont
import concurrent.futures
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from ultralytics import YOLO

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

# --- Configuration ---
CONTEXT_MODEL_PATH = r'runs/context_classification/best_model.h5'
BRAND_MODEL_PATH = r'runs/brand_classification/best_model.h5'
DETECT_MODEL_PATH = r'runs/detect/yolov11_object_detection/weights/best.pt'

# Load Class Names
def load_classes(path):
    try:
        with open(path, 'r') as f:
            data = json.load(f)
            return data.get('classes', [])
    except Exception as e:
        print(f"Error loading classes from {path}: {e}")
        return []

CONTEXT_CLASSES = load_classes(r'runs/context_classification/classes.json')
BRAND_CLASSES = load_classes(r'runs/brand_classification/classes.json')
TARGET_OBJECTS_FOR_BRAND = {'Banner', 'Beer-barrel', 'Beer-bottle', 'Beer-glass', 'Billboard', 'Poster'}

context_model = None
brand_model = None
detect_model = None

def load_models():
    global context_model, brand_model, detect_model
    print("Loading models...")
    try:        
        context_model = load_model(CONTEXT_MODEL_PATH)
        brand_model = load_model(BRAND_MODEL_PATH)
        print("Keras models loaded.")
            
        detect_model = YOLO(DETECT_MODEL_PATH)
        print("YOLO model loaded.")
    except Exception as e:
        print(f"Error loading models: {e}")

# Preprocessing for Keras models
def preprocess_image(image, target_size=(224, 224)):
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize(target_size)
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = image / 255.0
    return image

def predict_context(image_path):
    """Predict context using Keras model."""
    try:
        img = Image.open(image_path)
        processed_img = preprocess_image(img)
        preds = context_model.predict(processed_img, verbose=0)
        class_idx = np.argmax(preds[0])
        confidence = float(preds[0][class_idx])
        label = CONTEXT_CLASSES[class_idx] if class_idx < len(CONTEXT_CLASSES) else "Unknown"
        return {"label": label, "confidence": confidence}
    except Exception as e:
        print(f"Error in context prediction: {e}")
        return {"label": "Error", "confidence": 0.0}

def predict_objects(image_path):
    """Detect objects using YOLO model."""
    try:
        results = detect_model(image_path, verbose=False)
        detected_objects = []
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                
                if conf > 0.5:
                    label = detect_model.names[cls_id]
                    detected_objects.append({
                        "label": label,
                        "box": [x1, y1, x2, y2],
                        "confidence": conf
                    })
        return detected_objects
    except Exception as e:
        print(f"Error in object detection: {e}")
        return []

def predict_brand(image_path, box):
    """Predict brand for a cropped object."""
    try:
        img = Image.open(image_path)        
        cropped_img = img.crop((box[0], box[1], box[2], box[3]))                
        processed_img = preprocess_image(cropped_img)
        preds = brand_model.predict(processed_img, verbose=0)
        class_idx = np.argmax(preds[0])
        confidence = float(preds[0][class_idx])
        label = BRAND_CLASSES[class_idx] if class_idx < len(BRAND_CLASSES) else "Unknown"
        return {"label": label, "confidence": confidence}
    except Exception as e:
        print(f"Error in brand prediction: {e}")
        return {"label": "Error", "confidence": 0.0}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/', methods=['GET', 'POST'])
def index():
    return render_template('index.html', results=None)

@app.route('/predict', methods=['POST'])
def predict():
    if 'files' not in request.files:
        return redirect(request.url)
    
    files = request.files.getlist('files')
    results = []

    if context_model is None:
        load_models()

    for file in files:
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)

            # --- Step 1: Parallel Processing (Context + Detection) ---            
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future_context = executor.submit(predict_context, file_path)
                future_objects = executor.submit(predict_objects, file_path)
                
                context_result = future_context.result()
                objects_result = future_objects.result()

            # --- Step 2: Brand Classification for specific objects ---
            processed_objects = []
            img = Image.open(file_path)
            draw = ImageDraw.Draw(img)
                        
            try:
                font = ImageFont.truetype("arial.ttf", 20)
            except:
                font = ImageFont.load_default()

            for obj in objects_result:
                label = obj['label']
                box = obj['box']
                brand_info = None

                # Check if object needs brand classification
                if label in TARGET_OBJECTS_FOR_BRAND:
                    brand_result = predict_brand(file_path, box)
                    brand_info = f"{brand_result['label']} ({brand_result['confidence']:.2f})"
                    obj['brand'] = brand_result['label']
                    obj['brand_conf'] = f"{brand_result['confidence']:.2f}"
                
                processed_objects.append(obj)

                x1, y1, x2, y2 = box
                draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
                
                text = f"{label} {obj['confidence']:.2f}"
                if brand_info:
                    text += f" | {brand_info}"
                
                text_bbox = draw.textbbox((x1, y1), text, font=font)
                draw.rectangle(text_bbox, fill="red")
                draw.text((x1, y1), text, fill="white", font=font)
            
            context_text = f"Context: {context_result['label']} ({context_result['confidence']:.2f})"
            draw.rectangle([0, 0, 300, 30], fill="blue")
            draw.text((10, 5), context_text, fill="white", font=font)
            
            result_filename = f"processed_{filename}"
            result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
            img.save(result_path)

            results.append({
                'filename': filename,
                'image_url': url_for('static', filename=f'results/{result_filename}'),
                'context': context_result['label'],
                'context_conf': f"{context_result['confidence']:.2f}",
                'objects': processed_objects
            })

    return render_template('index.html', results=results)

if __name__ == '__main__':
    load_models()
    app.run(debug=True, port=5000)
