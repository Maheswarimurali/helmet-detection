from ultralytics import YOLO

model = YOLO("yolov8n.pt")        # pretrained weights, downloaded automatically
model.train(
    data="data.yaml",
    epochs=30,
    imgsz=640,
    batch=16,
    project="runs",
    name="helmet_train",
    seed=42,
)