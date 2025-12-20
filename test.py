from ultralytics import YOLO

model = YOLO("runs/detect/train2/weights/best.pt")
model.predict(
    source="RSY.v3i.yolov8/test/images",
    conf=0.4,
    save=True
)
