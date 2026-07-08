"""
train.py
Fine-tunes a YOLOv8 model on a fire/smoke dataset.

Usage:
    python train.py --data data.yaml --epochs 60 --imgsz 640 --model yolov8n.pt

Notes:
- `yolov8n.pt` is the small/fast pretrained checkpoint (downloaded automatically
  by ultralytics on first run). Swap to yolov8s.pt / yolov8m.pt for higher
  accuracy at the cost of speed, if your hardware allows it.
- Trained weights are saved under runs/detect/<name>/weights/best.pt
  Point detect.py at that file once training finishes.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train a YOLOv8 fire/smoke detector")
    parser.add_argument("--data", type=str, default="data.yaml", help="Path to data.yaml")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base model/checkpoint")
    parser.add_argument("--epochs", type=int, default=60, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--name", type=str, default="fire_detector", help="Run name")
    parser.add_argument("--device", type=str, default="", help="'' = auto, 'cpu', or GPU id e.g. '0'")
    return parser.parse_args()


def main():
    args = parse_args()

    if not Path(args.data).exists():
        raise FileNotFoundError(
            f"'{args.data}' not found. Create your dataset and data.yaml first "
            f"(see data.yaml comments for the expected folder layout)."
        )

    model = YOLO(args.model)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
        device=args.device or None,
        patience=15,          # early stopping if val metrics stall
        plots=True,
    )

    print("\nTraining complete.")
    print(f"Best weights saved to: runs/detect/{args.name}/weights/best.pt")
    print("Use that path with detect.py --weights ... for inference.")


if __name__ == "__main__":
    main()
