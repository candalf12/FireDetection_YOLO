import os
from ultralytics import YOLO


script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, "best.onnx")
model = YOLO(model_path)
results = model.predict(source="0", show=True, conf=0.5)