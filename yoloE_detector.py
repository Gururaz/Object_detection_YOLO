"""
YOLO-E Object Detection System
================================

This script provides a comprehensive interface for YOLO-E based object detection with the following features:

Features:
---------
1. Single Image Detection: Process and detect objects in a single image
2. Real-time Webcam Detection: Live object detection from webcam feed
3. Batch Processing: Detect objects in multiple images from a folder

Capabilities:
------------
- Automatic GPU/CPU detection and selection
- Text prompt-based detection (detect specific objects)
- Prompt-free detection (detect all objects in the scene)
- Multiple model support (YOLOv11 variants: s, m, l, x)
- Memory optimization with FP16 precision
- Batch processing with progress tracking

Usage:
------
python yolo_detector.py

The script will present an interactive menu to select:
1. Detection mode (image/webcam/batch)
2. Prompt mode (with custom prompts or detect all)
3. Model selection (default: yoloe-11l-seg.pt)

Requirements:
------------
- Python 3.8+
- ultralytics, opencv-python, torch
- YOLO-E model file (e.g., yoloe-11l-seg.pt)
- GPU with CUDA support (optional, falls back to CPU)

Key takeaways about YOLO-E: 

- YOLOE does not rely on a fixed class set.
- It detects object candidates using learned visual priors and filters them using language–vision similarity, enabling open-vocabulary detection beyond the original training classes, within the limits of visual compositionality.”
- It can detect objects without training
- The label can be not from one of the 80 classes
- YOLOE is performing semantic region filtering, not class remapping
- For QC-level reliability → train later

Author: Gururaj Horakeri
Date: January 2026
"""

import cv2
from ultralytics import YOLO
import torch
import glob
import os


# Comprehensive list of common objects for "detect all" mode
# Based on COCO dataset classes (80+ common objects)
DEFAULT_PROMPTS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]


def check_device():
    """
    Check CUDA availability and return appropriate device.
    
    Returns:
        tuple: (device_string, device_name) - e.g., ("cuda", "NVIDIA RTX 3080") or ("cpu", "CPU")
    """
    # Check if CUDA-enabled GPU is available
    if torch.cuda.is_available():
        device = "cuda"
        device_name = torch.cuda.get_device_name(0)
        return device, device_name
    else:
        return "cpu", "CPU"


def resize_for_display(image, max_width=1920, max_height=1080):
    """
    Resize image to fit within display bounds while maintaining aspect ratio.
    
    Args:
        image: Input image (numpy array)
        max_width: Maximum width for display (default: 1920)
        max_height: Maximum height for display (default: 1080)
    
    Returns:
        Resized image that fits within the specified bounds
    """
    height, width = image.shape[:2]
    
    # Check if resizing is needed
    if width <= max_width and height <= max_height:
        return image
    
    # Calculate scaling factor to fit within bounds
    width_scale = max_width / width
    height_scale = max_height / height
    scale = min(width_scale, height_scale)
    
    # Calculate new dimensions
    new_width = int(width * scale)
    new_height = int(height * scale)
    
    # Resize image
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    
    return resized


def detect_on_image(model, image_path, output_path="detection_output.jpg", device="cuda"):
    """
    Detect objects in a single image and save/display results.
    
    Args:
        model: YOLO model instance
        image_path: Path to input image
        output_path: Path to save annotated output image
        device: Device to run inference on ("cuda" or "cpu")
    """
    print(f"\n[IMAGE DETECTION MODE]")
    print(f"Processing: {image_path}")
    
    # Validate image path exists
    if not os.path.exists(image_path):
        print(f"❌ Error: Image file not found at '{image_path}'")
        print(f"   Please check the path and try again.")
        return
    
    # Validate it's a file, not a directory
    if not os.path.isfile(image_path):
        print(f"❌ Error: '{image_path}' is not a file")
        return
    
    # Load image
    try:
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ Error: Could not load image from '{image_path}'")
            print(f"   The file may not be a valid image format (supported: jpg, png, jpeg)")
            return
    except Exception as e:
        print(f"❌ Error reading image: {e}")
        return
    
    # Run detection with specified parameters
    try:
        results = model.predict(
            image,
            conf=0.3,        # Confidence threshold (30%)
            imgsz=640,       # Input image size for inference
            device=0 if device == "cuda" else "cpu"  # GPU index 0 or CPU
        )
    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        return
    
    # Visualize results
    try:
        annotated_image = results[0].plot()
        
        # Save output
        # Create output directory if it doesn't exist
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        
        cv2.imwrite(output_path, annotated_image)
        print(f"✓ Saved result to: {output_path}")
        
        # Display (resize if too large for screen)
        display_image = resize_for_display(annotated_image)
        cv2.imshow("Detection Result", display_image)
        print(f"✓ Detected {len(results[0].boxes)} objects")
        print("Press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception as e:
        print(f"❌ Error saving/displaying results: {e}")
        return


def detect_on_webcam(model, device="cuda"):
    """
    Detect objects in real-time from webcam feed.
    
    Args:
        model: YOLO model instance
        device: Device to run inference on ("cuda" or "cpu")
    """
    print(f"\n[WEBCAM DETECTION MODE]")
    
    # Open webcam (0 = default camera, 1 = external camera if available)
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Error: Could not open webcam")
            print("   Please check if your webcam is connected and not being used by another application.")
            return
    except Exception as e:
        print(f"❌ Error accessing webcam: {e}")
        return
    
    print("Press 'q' to quit")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️  Warning: Failed to grab frame from webcam")
                break
            
            # Run inference with memory optimization
            try:
                results = model.predict(
                    frame,
                    conf=0.3,        # Confidence threshold
                    verbose=False,
                    imgsz=480,       # Image size (lower = less memory)
                    device=0 if device == "cuda" else "cpu"
                )
                
                # Draw bounding boxes and labels
                annotated_frame = results[0].plot()
                
                # Display (resize if too large for screen)
                display_frame = resize_for_display(annotated_frame)
                cv2.imshow("YOLOE Webcam Detection", display_frame)
            except Exception as e:
                print(f"⚠️  Warning: Prediction error: {e}")
                # Continue to next frame instead of crashing
                continue
            
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("\n⚠️  Detection interrupted by user")
    except Exception as e:
        print(f"❌ Error during webcam detection: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def detect_batch(model, input_folder="input_images", output_folder="output_images", device="cuda"):
    """
    Detect objects in multiple images (batch processing).
    
    Args:
        model: YOLO model instance
        input_folder: Folder containing input images
        output_folder: Folder to save annotated images
        device: Device to run inference on ("cuda" or "cpu")
    """
    print(f"\n[BATCH DETECTION MODE]")
    
    # Validate input folder exists
    if not os.path.exists(input_folder):
        print(f"❌ Error: Input folder '{input_folder}' does not exist")
        print(f"   Please create the folder or provide a valid path.")
        return
    
    # Validate it's a directory
    if not os.path.isdir(input_folder):
        print(f"❌ Error: '{input_folder}' is not a directory")
        return
    
    # Create output folder if it doesn't exist
    try:
        os.makedirs(output_folder, exist_ok=True)
    except Exception as e:
        print(f"❌ Error creating output folder '{output_folder}': {e}")
        return
    
    # Get all images in the folder (jpg, png, jpeg)
    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG", "*.JPEG"]
    image_files = []
    try:
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join(input_folder, ext)))
    except Exception as e:
        print(f"❌ Error reading folder: {e}")
        return
    
    if not image_files:
        print(f"⚠️  No images found in '{input_folder}' folder")
        print(f"   Supported formats: jpg, jpeg, png")
        print(f"   Please add images to the folder and try again.")
        return
    
    print(f"✓ Found {len(image_files)} images to process")
    
    processed = 0
    failed = 0
    
    for i, img_path in enumerate(image_files, 1):
        print(f"Processing [{i}/{len(image_files)}]: {os.path.basename(img_path)}")
        
        try:
            image = cv2.imread(img_path)
            if image is None:
                print(f"  ⚠️  Skipped: Could not read image")
                failed += 1
                continue
            
            # Run detection
            results = model.predict(
                image, 
                conf=0.3, 
                imgsz=480, 
                verbose=False,
                device=0 if device == "cuda" else "cpu"
            )
            
            # Save result
            filename = os.path.basename(img_path)
            output_path = os.path.join(output_folder, f"detected_{filename}")
            annotated = results[0].plot()
            cv2.imwrite(output_path, annotated)
            
            print(f"  ✓ Detected {len(results[0].boxes)} objects -> Saved to: {output_path}")
            processed += 1
        except Exception as e:
            print(f"  ❌ Error processing image: {e}")
            failed += 1
            continue
    
    print(f"\n" + "="*60)
    print(f"Batch processing complete!")
    print(f"  Processed: {processed}/{len(image_files)} images")
    if failed > 0:
        print(f"  Failed: {failed} images")
    print(f"  Output folder: '{output_folder}'")
    print("="*60)


def get_user_prompts():
    """
    Get detection prompts from user input.
    
    Returns:
        list or None: List of prompt strings, or None for prompt-free detection
    """
    print("\n" + "="*60)
    print("Prompt Mode Selection")
    print("="*60)
    print("1. With Prompts (Detect specific objects)")
    print("2. Without Prompts (Detect all objects in the scene)")
    print("="*60)
    
    prompt_choice = input("Enter your choice (1 or 2): ").strip()
    
    if prompt_choice == "1":
        print("\nEnter detection prompts (comma-separated).")
        print("Examples:")
        print("  - person, car, dog")
        print("  - bottle, laptop, phone")
        print("  - person wearing hat, red car, cat sleeping")
        
        user_input = input("\nYour prompts: ").strip()
        if user_input:
            # Split by comma and clean up whitespace
            prompts = [p.strip() for p in user_input.split(",") if p.strip()]
            if prompts:
                return prompts
            else:
                print("No valid prompts entered. Using default prompts.")
                return ["person", "car", "bottle", "laptop", "phone"]
        else:
            print("No prompts entered. Using default prompts.")
            return ["person", "car", "bottle", "laptop", "phone"]
    
    elif prompt_choice == "2":
        print("\n🎯 Prompt-free mode selected.")
        print("   Using comprehensive COCO dataset classes (80+ objects)")
        return "DETECT_ALL"  # Special marker for detect-all mode (not a list)
    
    else:
        print("\nInvalid choice. Using prompt-free mode.")
        return "DETECT_ALL"


def get_model_path():
    """
    Get model file path from user.
    
    Returns:
        str: Path to the model file
    """
    print("\n" + "="*60)
    print("Model Selection")
    print("="*60)
    print("Available YOLO-E models (by size):")
    print("  - yoloe-11s-seg.pt  (Small - Fastest, less accurate)")
    print("  - yoloe-11m-seg.pt  (Medium - Balanced)")
    print("  - yoloe-11l-seg.pt  (Large - Recommended, good balance)")
    print("  - yoloe-11x-seg.pt  (Extra Large - Slowest, most accurate)")
    print("\nDefault: yoloe-11l-seg.pt")
    print("="*60)
    
    model_path = input("Enter model filename (or press Enter for default): ").strip()
    
    if not model_path:
        model_path = "yoloe-11l-seg.pt"
        print(f"Using default model: {model_path}")
    else:
        print(f"Using model: {model_path}")
    
    # Check if model file exists
    if not os.path.exists(model_path):
        print(f"\nWarning: Model file '{model_path}' not found in current directory.")
        print("The script will attempt to download it automatically.")
    
    return model_path


def main():
    """Main function to run the YOLO-E detection system with interactive menu."""
    print("="*60)
    print("YOLO-E Object Detection System")
    print("="*60)
    
    # Check device availability
    device, device_name = check_device()
    print(f"\n🔧 Device Status:")
    print(f"   Using: {device_name} ({device.upper()})")
    if device == "cpu":
        print("   ⚠️  CUDA not available. Running on CPU (slower performance)")
    else:
        print(f"   ✓  GPU acceleration enabled")
    
    # Get model selection from user
    model_path = get_model_path()
    
    # Clear GPU cache if using CUDA to free up memory
    if device == "cuda":
        torch.cuda.empty_cache()
        print(f"\n✓ GPU cache cleared")
    
    # Load YOLO-E model
    print(f"\n📥 Loading YOLO-E model from '{model_path}'...")
    try:
        model = YOLO(model_path).to(device)
        print("✓ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("Please ensure the model file exists or check your internet connection for auto-download.")
        return
    
    # Get prompt configuration from user
    prompts = get_user_prompts()
    
    if prompts == "DETECT_ALL":
        # Prompt-free detection (use comprehensive COCO classes)
        print(f"\n🎯 Detection Mode: Prompt-Free (Detect All Objects)")
        print(f"   Using {len(DEFAULT_PROMPTS)} common object classes")
        try:
            model.model.float()  # Ensure float32 precision for text encoding
            text_pe = model.get_text_pe(DEFAULT_PROMPTS)  # Get text prompt embeddings
            model.set_classes(DEFAULT_PROMPTS, text_pe)  # Set detection classes
        except Exception as e:
            print(f"❌ Error setting default prompts: {e}")
            return
    elif prompts is not None:
        # Prompt-based detection
        print(f"\n🎯 Detection Mode: Prompt-Based")
        print(f"   Prompts: {prompts}")
        try:
            # Ensure model is in float32 for get_text_pe to avoid dtype mismatch
            model.model.float()
            text_pe = model.get_text_pe(prompts)
            model.set_classes(prompts, text_pe)
        except Exception as e:
            print(f"❌ Error setting prompts: {e}")
            print("   Continuing with default prompts...")
            try:
                model.model.float()
                text_pe = model.get_text_pe(DEFAULT_PROMPTS)
                model.set_classes(DEFAULT_PROMPTS, text_pe)
            except:
                return
    else:
        # Fallback to default prompts
        print(f"\n🎯 Detection Mode: Default")
        print(f"   Using {len(DEFAULT_PROMPTS)} common object classes")
        try:
            model.model.float()
            text_pe = model.get_text_pe(DEFAULT_PROMPTS)
            model.set_classes(DEFAULT_PROMPTS, text_pe)
        except Exception as e:
            print(f"❌ Error setting default prompts: {e}")
            return
    
    # Main menu loop - runs until user exits
    while True:
        try:
            print("\n" + "="*60)
            print("Select Detection Mode:")
            print("="*60)
            print("1. Detect on Single Image")
            print("2. Detect on Webcam (Real-time)")
            print("3. Batch Detection (Multiple Images)")
            print("4. Change Prompts")
            print("5. Exit")
            print("="*60)
            
            choice = input("Enter your choice (1-5): ").strip()
            
            if choice == "1":
                # Single image detection
                image_path = input("\nEnter image path (or press Enter for 'sample_image.jpg'): ").strip()
                if not image_path:
                    image_path = "sample_image.jpg"
                output_path = input("Enter output path (or press Enter for 'detection_output.jpg'): ").strip()
                if not output_path:
                    output_path = "detection_output.jpg"
                detect_on_image(model, image_path, output_path, device)
                
            elif choice == "2":
                # Webcam detection
                detect_on_webcam(model, device)
                
            elif choice == "3":
                # Batch detection
                input_folder = input("\nEnter input folder (or press Enter for 'input_images'): ").strip()
                if not input_folder:
                    input_folder = "input_images"
                output_folder = input("Enter output folder (or press Enter for 'output_images'): ").strip()
                if not output_folder:
                    output_folder = "output_images"
                detect_batch(model, input_folder, output_folder, device)
                
            elif choice == "4":
                # Change prompts
                prompts = get_user_prompts()
                if prompts == "DETECT_ALL":
                    print(f"\n✓ Switched to prompt-free mode (detect all objects)")
                    print(f"   Using {len(DEFAULT_PROMPTS)} common object classes")
                    try:
                        model.model.float()
                        text_pe = model.get_text_pe(DEFAULT_PROMPTS)
                        model.set_classes(DEFAULT_PROMPTS, text_pe)
                    except Exception as e:
                        print(f"❌ Error resetting to prompt-free mode: {e}")
                elif prompts is not None:
                    print(f"\n✓ Prompts updated: {prompts}")
                    try:
                        # Ensure model is in float32 for get_text_pe to avoid dtype mismatch
                        model.model.float()
                        text_pe = model.get_text_pe(prompts)
                        model.set_classes(prompts, text_pe)
                    except Exception as e:
                        print(f"❌ Error updating prompts: {e}")
                        print("   Please try again or continue with current settings.")
                else:
                    print(f"\n✓ Using default prompts")
                    try:
                        model.model.float()
                        text_pe = model.get_text_pe(DEFAULT_PROMPTS)
                        model.set_classes(DEFAULT_PROMPTS, text_pe)
                    except Exception as e:
                        print(f"❌ Error setting default prompts: {e}")
                
            elif choice == "5":
                # Exit
                print("\n" + "="*60)
                print("Exiting YOLO-E Detection System... Goodbye!")
                print("="*60)
                break
                
            else:
                print("\n❌ Invalid choice. Please enter 1, 2, 3, 4, or 5.")
        
        except KeyboardInterrupt:
            print("\n\n⚠️  Program interrupted by user (Ctrl+C)")
            print("Exiting...")
            break
        except Exception as e:
            print(f"\n❌ Unexpected error: {e}")
            print("Returning to main menu...")


if __name__ == "__main__":
    main()
