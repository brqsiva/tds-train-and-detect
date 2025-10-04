from ultralytics import YOLO
import os
import cv2
import numpy as np

# Load YOLOv8 model
model = YOLO('runs/detect/train/weights/best.pt')  # adjust path

# Folder with images
image_folder = "imagestodetect"
image_files = [f for f in os.listdir(image_folder) if f.lower().endswith('.png')]

if not image_files:
    print("No PNG images found in folder:", image_folder)
    exit()

for img_file in image_files:
    img_path = os.path.join(image_folder, img_file)
    img = cv2.imread(img_path)
    
    # YOLO prediction
    results = model.predict(source=img, save=False, imgsz=640)
    
    boxes = results[0].boxes
    detected = []
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        cls_id = int(box.cls[0])
        cls_name = results[0].names[cls_id]
        detected.append((x1.item(), cls_name))
    
    detected_sorted = sorted(detected, key=lambda x: x[0])
    detected_string = ''.join([cls_name for _, cls_name in detected_sorted])
    
    # Create right-side text panel
    h, w, c = img.shape
    panel_width = 300
    text_area = np.ones((h, panel_width, 3), dtype=np.uint8) * 255  # white panel

    # Adjust font scale based on image height
    font_scale = h / 120  # tweak this number if needed
    thickness = max(1, int(h / 200))
    
    # Get text size
    (text_w, text_h), baseline = cv2.getTextSize(detected_string, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    
    # Center text vertically and horizontally
    x_text = 10
    y_text = (h + text_h) // 2  # vertically centered
    
    cv2.putText(text_area, detected_string, (x_text, y_text), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (0,0,0), thickness, cv2.LINE_AA)
    
    # Combine image and panel
    combined = np.hstack((img, text_area))
    
    cv2.imshow("Detection", combined)
    cv2.waitKey(0)

cv2.destroyAllWindows()
