from ultralytics import YOLO
import json
import cv2
import os

# ---------- PATHS ----------
MODEL_PATH = r"C:\Users\sree9\OneDrive\Desktop\FINAL YEAR PROJECT\runs\detect\train2\weights\best.pt"
IMAGE_DIR = r"C:\Users\sree9\OneDrive\Desktop\FINAL YEAR PROJECT\RSY.v3i.yolov8\test\images"
OUTPUT_DIR = r"C:\Users\sree9\OneDrive\Desktop\FINAL YEAR PROJECT\output_with_specs"
SPECS_JSON = r"C:\Users\sree9\OneDrive\Desktop\FINAL YEAR PROJECT\firearm_specs_detailed.json"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- LOAD MODEL ----------
model = YOLO(MODEL_PATH)

# ---------- LOAD SPECS ----------
with open(SPECS_JSON, "r", encoding="utf-8") as f:
    firearm_specs = json.load(f)

# ---------- RUN PREDICTION ----------
results = model.predict(source=IMAGE_DIR, conf=0.2)

for r in results:
    img = cv2.imread(r.path)

    if r.boxes is None:
        continue

    for box in r.boxes:
        cls_id = int(box.cls[0])
        class_name = model.names[cls_id]

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Draw bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Fetch specs from JSON
        specs = firearm_specs.get(class_name, {})

        text_y = y1 - 10
        cv2.putText(img, class_name, (x1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        for key, value in specs.items():
            text_y -= 18
            cv2.putText(
                img,
                f"{key}: {value}",
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 0),
                1
            )

    # Save output
    output_path = os.path.join(OUTPUT_DIR, os.path.basename(r.path))
    cv2.imwrite(output_path, img)

print("✅ Detection + Weapon Specs overlay completed.")