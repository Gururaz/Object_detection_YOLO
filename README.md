# YOLO-E Object Detection System

A comprehensive Python-based object detection system using YOLO-E (You Only Look Once - Extended) for real-time and batch image processing.

## Overview

This project provides an interactive interface for performing object detection using YOLO-E models with support for custom text prompts, enabling open-vocabulary detection beyond traditional fixed class sets.

## Features

- Single Image Detection: Process and analyze individual images
- Real-time Webcam Detection: Live object detection from camera feed
- Batch Processing: Detect objects across multiple images in a folder
- Text Prompt-Based Detection: Specify custom objects to detect
- Prompt-Free Detection: Automatically detect all common objects
- GPU/CPU Auto-Detection: Automatic hardware optimization
- Multiple Model Support: Compatible with YOLOv11 variants (s, m, l, x)

## Key Capabilities

- Open-vocabulary detection (not limited to pre-trained classes)
- Detects objects without additional training
- Semantic region filtering using language-vision similarity
- Memory optimization with FP16 precision
- Progress tracking for batch operations

## Requirements

Python 3.8 or higher

### Dependencies

- ultralytics
- opencv-python
- torch
- torchvision (with CUDA support for GPU acceleration)

### Model File

YOLO-E model file (e.g., yoloe-11l-seg.pt)
The script will attempt to download the model automatically if not found locally.

## Installation

1. Clone this repository or download the script

2. Install required packages:
```
pip install ultralytics opencv-python torch torchvision
```

3. Place your YOLO-E model file in the project directory or let the script download it automatically

## Usage

Run the script:
```
python yoloE_detector.py
```

Follow the interactive menu to:
1. Select model size (small, medium, large, extra-large)
2. Choose prompt mode (with custom prompts or detect all)
3. Select detection mode (image, webcam, or batch)

### Detection Modes

**Single Image Detection**
- Input: Path to a single image file
- Output: Annotated image with detected objects
- Default input: sample_image.jpg
- Default output: detection_output.jpg

**Webcam Detection**
- Input: Real-time camera feed
- Output: Live display with detection boxes
- Press 'q' to quit

**Batch Detection**
- Input: Folder containing multiple images
- Output: Folder with all annotated images
- Default input folder: input_images
- Default output folder: output_images
- Supported formats: JPG, JPEG, PNG

### Prompt Modes

**With Prompts**
Enter custom objects to detect (comma-separated)
Example: person, car, dog, laptop, phone

**Without Prompts**
Uses comprehensive COCO dataset classes (80+ common objects)
Automatically detects all recognizable objects in the scene

## Model Options

- yoloe-11s-seg.pt: Small (fastest, less accurate)
- yoloe-11m-seg.pt: Medium (balanced)
- yoloe-11l-seg.pt: Large (recommended, good balance)
- yoloe-11x-seg.pt: Extra Large (slowest, most accurate)

## Configuration

Default confidence threshold: 0.3 (30%)
Default image size for inference: 640px (single image), 480px (webcam/batch)
Display resolution limit: 1920x1080

## Hardware Requirements

**Minimum:**
- CPU: Multi-core processor
- RAM: 8GB
- Storage: 2GB free space

**Recommended:**
- GPU: NVIDIA GPU with CUDA support (RTX series or better)
- RAM: 16GB
- Storage: 5GB free space

## About YOLO-E

YOLO-E is an advanced object detection model that:
- Does not rely on a fixed class set
- Uses learned visual priors to detect object candidates
- Filters detections using language-vision similarity
- Enables open-vocabulary detection beyond original training classes
- Performs semantic region filtering rather than class remapping

## Notes

- GPU acceleration significantly improves performance
- For production use, consider additional training for quality control reliability
- The model can detect objects not in the original 80 COCO classes
- Larger models provide better accuracy but require more computational resources

## Author

Gururaj Horakeri

## Date

January 2026

## License

This project is provided as-is for educational and research purposes.
