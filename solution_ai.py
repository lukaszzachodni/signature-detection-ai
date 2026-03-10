from ultralytics import YOLO
import cv2
import sys
import os
import numpy as np
from pdf2image import convert_from_path
from PIL import Image

def load_image(file_path):
    """
    Loads an image from file_path. If the file is a PDF, converts the first page to an image.
    Using pdf2image with poppler-utils (system-level) to handle document scans.
    """
    if file_path.lower().endswith('.pdf'):
        print(f"Converting PDF {file_path} to image...")
        # We take only the first page for this proof-of-concept
        pages = convert_from_path(file_path, first_page=1, last_page=1)
        if not pages:
            return None
        # Convert PIL image (RGB) to OpenCV format (BGR)
        img_rgb = np.array(pages[0])
        return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    else:
        # Standard OpenCV image loading
        return cv2.imread(file_path)

def process_file(file_path, model, output_base_dir):
    """
    Processes a single file and categorizes it into signed/unsigned/to_verify.
    
    HOW YOLO WORKS HERE:
    1. model.predict() takes the image and runs it through the neural network.
    2. It returns a list of 'Results' objects containing bounding boxes, classes, and confidence scores.
    3. We iterate over these results to visualize and decide on the category.
    """
    filename = os.path.basename(file_path)
    
    print(f"\n--- Processing: {filename} ---")
    img = load_image(file_path)
    if img is None:
        print(f"Error: Could not load or convert {file_path}")
        return

    print("Running inference...")
    # Inference parameters:
    # - conf=0.25: Only detections with >25% confidence are returned.
    # - save=False: We don't want YOLO to save its own internal plots.
    results = model.predict(source=img, conf=0.25, save=False)

    detected_count = 0
    max_conf = 0
    
    # YOLO can return multiple result objects (e.g. if multiple images were passed)
    for result in results:
        # Get detected boxes as a numpy array for easier processing
        boxes = result.boxes.cpu().numpy()
        for box in boxes:
            detected_count += 1
            # x1, y1 (top-left) and x2, y2 (bottom-right) coordinates
            x1, y1, x2, y2 = box.xyxy[0].astype(int)
            
            # class_id (0, 1, etc.) and its human-readable name (e.g., 'signature')
            cls_id = int(box.cls[0])
            cls_name = result.names[cls_id]
            
            # Confidence score (0.0 to 1.0) - how sure the model is
            conf = box.conf[0]
            
            if conf > max_conf:
                max_conf = conf
            
            # Visuals: Red for stamps, Blue for signatures
            color = (0, 0, 255) if 'stamp' in cls_name.lower() else (255, 0, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            
            label = f"{cls_name} {conf:.2f}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(img, (x1, y1 - 20), (x1 + w, y1), color, -1)
            cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # CATEGORIZATION LOGIC:
    # 1. 'unsigned' - Model found absolutely nothing (detected_count == 0).
    # 2. 'signed'   - Model found at least one object with high confidence (> 80%).
    # 3. 'to_verify'- Model found something, but it's unsure (25% < conf < 80%).
    if detected_count == 0:
        category = "unsigned"
    elif max_conf > 0.8:
        category = "signed"
    else:
        category = "to_verify"

    # Save to the specific subdirectory
    category_dir = os.path.join(output_base_dir, category)
    os.makedirs(category_dir, exist_ok=True)
    
    output_path = os.path.join(category_dir, f"detected_{os.path.splitext(filename)[0]}.jpg")
    cv2.imwrite(output_path, img)
    
    print(f"Finished {filename}. Category: {category.upper()} (Count: {detected_count}, MaxConf: {max_conf:.2f})")
    print(f"Output saved to: {output_path}")

def main():
    if len(sys.argv) < 2:
        print("Usage: python solution_ai.py <input_path> [model_path] [output_dir]")
        return

    input_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else 'best.pt'
    
    if len(sys.argv) > 3:
        output_dir = sys.argv[3]
    else:
        output_dir = os.path.join(os.path.dirname(input_path) if os.path.isfile(input_path) else input_path, "output_ai")
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory set to: {os.path.abspath(output_dir)}")

    # 1. Load the YOLO Model
    # We use Ultralytics YOLOv8. If 'best.pt' (custom trained) is not found, 
    # it falls back to 'yolov8n.pt' (pre-trained on common objects).
    if not os.path.exists(model_path):
        print(f"Warning: Custom model '{model_path}' not found. Falling back to generic YOLOv8n.")
        model = YOLO('yolov8n.pt') 
    else:
        print(f"Loading custom model: {model_path}")
        model = YOLO(model_path)

    # 2. Collect files (Non-recursive)
    supported_ext = ('.pdf', '.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    files_to_process = []
    
    if os.path.isfile(input_path):
        files_to_process.append(input_path)
    elif os.path.isdir(input_path):
        for f in os.listdir(input_path):
            full_path = os.path.join(input_path, f)
            if os.path.isfile(full_path) and f.lower().endswith(supported_ext):
                files_to_process.append(full_path)
        
        if not files_to_process:
            print(f"Debug: Directory {input_path} contains: {os.listdir(input_path)}")
    else:
        print(f"Error: {input_path} is not a valid file or directory.")
        return

    print(f"Found {len(files_to_process)} files to process.")

    # 3. Process loop
    for file in files_to_process:
        try:
            process_file(file, model, output_dir)
        except Exception as e:
            print(f"Failed to process {file}: {e}")

if __name__ == "__main__":
    main()
