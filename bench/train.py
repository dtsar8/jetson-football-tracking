"""Fine-Tuning YOLO auf öffentlichem Datensatz (PC/Colab mit GPU).

Beispiel: python train/train.py --data datasets/mydata.yaml --model yolov8n.pt --epochs 50
Ergebnis: runs/train/<name>/weights/best.pt + results.csv (Loss/mAP-Kurven) -> Trainings-Nachweis.
"""
import argparse

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="Ultralytics dataset.yaml (öffentlicher Datensatz)")
ap.add_argument("--model", default="yolov8n.pt")
ap.add_argument("--epochs", type=int, default=50)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--name", default="finetune")
a = ap.parse_args()

model = YOLO(a.model)
model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, project="runs/train", name=a.name, exist_ok=True)
metrics = model.val(data=a.data, imgsz=a.imgsz)
print(f"mAP50={metrics.box.map50:.4f} mAP50-95={metrics.box.map:.4f}")
model.export(format="onnx", imgsz=a.imgsz, opset=17, simplify=True)
