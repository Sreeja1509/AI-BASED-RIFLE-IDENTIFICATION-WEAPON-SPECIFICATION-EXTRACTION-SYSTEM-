from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(
    data="RSY.v3i.yolov8/data.yaml",
    imgsz=640,
    epochs=50
)
