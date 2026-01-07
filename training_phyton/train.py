from ultralytics import YOLO

import os

model = YOLO("yolov8n.pt")

data_path = os.path.join('datasets','Fire-Detection-YOLOv8', 'data.yaml')

if not os.path.exists(data_path):
    print("Data path does not exists at {data_path}")
    print ("CHECK AGAIN!")
else:
    model.train(data=data_path, epochs=50, imgsz= 640, device= 'mps')
    success = model.export(format= 'onnx')