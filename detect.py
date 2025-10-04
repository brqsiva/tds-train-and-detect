from ultralytics import YOLO
import os
from PIL import Image

# 1️⃣ Load your trained YOLOv8 weights
model = YOLO('runs/detect/train/weights/best.pt')  # adjust path if needed

# 2️⃣ Folder containing images
image_folder = "imagestodetect"

# 3️⃣ Get all PNG files
image_files = [f for f in os.listdir(image_folder) if f.lower().endswith('.png')]

if not image_files:
    print("No PNG images found in folder:", image_folder)
    exit()

# 4️⃣ Loop through each image
for img_file in image_files:
    img_path = os.path.join(image_folder, img_file)
    
    # Optional: show the image (requires a GUI)
    # Image.open(img_path).show()

    # Run prediction
    results = model.predict(source=img_path, save=False, imgsz=640)
    
    # Extract boxes and class names
    boxes = results[0].boxes
    detected = []
    
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        cls_id = int(box.cls[0])
        cls_name = results[0].names[cls_id]
        detected.append((x1.item(), cls_name))
    
    # Sort left-to-right
    detected_sorted = sorted(detected, key=lambda x: x[0])
    
    # Join class names into a string
    detected_string = ''.join([cls_name for _, cls_name in detected_sorted])
    
    # Print filename and detected text
    print(f"{img_file} : {detected_string}")
