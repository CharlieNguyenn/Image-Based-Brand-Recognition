"""
Main training script to train all models:
1. YOLOv11 Object Detection
2. ResNet Brand Classification
3. ResNet Context Classification
"""

import argparse
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description='Train all models for Image-Based Brand Recognition')
    parser.add_argument('--task', type=str, choices=['all', 'detection', 'brand', 'context'],
                        default='all', help='Which task to train (default: all)')
    parser.add_argument('--skip-detection', action='store_true', help='Skip object detection training')
    parser.add_argument('--skip-brand', action='store_true', help='Skip brand classification training')
    parser.add_argument('--skip-context', action='store_true', help='Skip context classification training')
    
    args = parser.parse_args()
    
    tasks_to_run = []
    
    if args.task == 'all':
        if not args.skip_detection:
            tasks_to_run.append('detection')
        if not args.skip_brand:
            tasks_to_run.append('brand')
        if not args.skip_context:
            tasks_to_run.append('context')
    else:
        tasks_to_run.append(args.task)
    
    print("=" * 60)
    print("Image-Based Brand Recognition - Training Script")
    print("=" * 60)
    print(f"\nTasks to run: {', '.join(tasks_to_run)}\n")
        
    for task in tasks_to_run:
        print("\n" + "=" * 60)
        print(f"Starting {task.upper()} training...")
        print("=" * 60 + "\n")
        
        try:
            if task == 'detection':
                from train_object_detection import train_yolov11
                train_yolov11()
            elif task == 'brand':
                from train_brand_classification import train_brand_classification
                train_brand_classification()
            elif task == 'context':
                from train_context_classification import train_context_classification
                train_context_classification()
        except Exception as e:
            print(f"\nError during {task} training: {str(e)}")
            print(f"Skipping {task} and continuing with other tasks...")
            continue
        
        print(f"\n✓ {task.upper()} training completed successfully!")
    
    print("\n" + "=" * 60)
    print("All training tasks completed!")
    print("=" * 60)

if __name__ == "__main__":
    main()
