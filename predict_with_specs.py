from ultralytics import YOLO

model = YOLO(
    r"C:\Users\sree9\OneDrive\Desktop\FINAL YEAR PROJECT\runs\detect\train2\weights\best.pt"
)

results = model.predict(
    source=r"C:\Users\sree9\OneDrive\Desktop\FINAL YEAR PROJECT\RSY.v3i.yolov8\test\images",
    conf=0.2,
    save=True
)

print("Prediction completed.")
