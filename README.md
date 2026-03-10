# Signature & Stamp Detection (AI Solution)

This solution uses **YOLOv8** (You Only Look Once v8) – a state-of-the-art Deep Learning model for object detection.

## How it works (Technical Breakdown)

### 1. Model Loading
The script uses the `ultralytics` library. It attempts to load a custom model file (`best.pt`). If not found, it uses the generic `yolov8n.pt` model. 
- **YOLOv8n** is the "Nano" version, which is very fast and can run efficiently on a standard CPU.

### 2. PDF & Image Processing
- **PDFs:** Since the AI model works on image pixels, we use `pdf2image` to convert the first page of any PDF into a high-quality image before processing.
- **Inference:** The image is passed through the neural network (`model.predict()`). The model "looks" at the entire image at once and identifies areas that look like signatures or stamps.

### 3. Categorization Logic
After the model returns its findings, we categorize the document:
- **`signed`**: If the model finds a signature/stamp and is **very sure** about it (confidence score > 80%).
- **`unsigned`**: If the model finds **nothing** at all.
- **`to_verify`**: If the model finds something, but is **unsure** (confidence between 25% and 80%). These are the documents you should check manually.

## Prerequisites
- Docker & Docker Compose
- (Optional) A trained model file named `best.pt` in this directory.

## Installation & Running

### 1. Build the Docker image
```bash
docker build -t signature-ai .
```

### 2. Run Interactively (Recommended)
This mode allows you to stay inside the container and run the script manually.

```bash
# 1. Start the container in the background
docker-compose up -d

# 2. Enter the container
docker exec -it signature-ai-dev bash

# 3. Inside the container, run the detection:
python solution_ai.py /data /app/yolov8n.pt /app/output
```

### 3. Quick Run (One-off command)
```bash
docker-compose run --rm signature-ai python solution_ai.py /data /app/yolov8n.pt /app/output
```

## Hardware Requirements
- **CPU Mode:** Works on any modern PC with 8GB+ RAM. ~1 second per page.
- **GPU Mode:** Requires NVIDIA GPU + NVIDIA Container Toolkit. Inference drops to milliseconds.

## Project Status & Production Deployment Roadmap

### Current Implementation (Proof of Concept)
The current solution provides the complete technical pipeline (PDF/Image ingestion -> Pre-processing -> Inference -> Automated Categorization). It demonstrates the ability to integrate Deep Learning models into a containerized, scalable environment.

### 1. Model Fine-Tuning (Critical Step)
The provided script currently utilizes a **base YOLOv8n model** (pre-trained on the COCO dataset). For high-precision detection in a production environment, the following steps are required:
- **Dataset Preparation:** Collect approximately 500-1000 authentic transport documents.
- **Annotation:** Use tools like CVAT or Roboflow to label `signature` and `stamp` classes with bounding boxes.
- **Transfer Learning:** Perform supervised fine-tuning of the YOLOv8n architecture on the annotated dataset. This will "teach" the model to distinguish human ink strokes from printed text or table lines.

### 2. Implementation of Verification Logic
The script includes a heuristic categorization ("signed", "unsigned", "to_verify") based on confidence scores. This allows for:
- **Automated Workflow:** Documents with high confidence (>0.9) can be processed automatically.
- **Human-in-the-loop:** Documents in the `to_verify` folder are flagged for manual review, ensuring 100% reliability of the business process.

### 3. Scaling for Production
To deploy this at scale, the following architectural improvements are recommended:
- **Inference Server:** Replace the standalone script with a dedicated inference server (e.g., **NVIDIA Triton** or **FastAPI**) to handle concurrent requests.
- **Asynchronous Processing:** Integrate a message broker (e.g., **RabbitMQ/Redis**) to process document queues without blocking the main application.
- **Cloud/GPU Acceleration:** Utilize GPU-accelerated instances (AWS G4/G5) to achieve sub-second processing for high-volume batches.

## Why AI?
Unlike pure Python/OpenCV (which looks for "blobs"), AI understands **context**. It knows what a signature *looks like*, so it won't be fooled by a dark spot or a line in a table as easily as traditional methods.
