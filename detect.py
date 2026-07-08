"""
detect.py
Real-time fire & smoke detection using a YOLOv8 model + OpenCV.

Usage:
    # Webcam (default camera index 0)
    python detect.py --weights runs/detect/fire_detector/weights/best.pt --source 0

    # Video file
    python detect.py --weights best.pt --source path/to/video.mp4

    # Single image
    python detect.py --weights best.pt --source path/to/image.jpg

    # RTSP / IP camera stream
    python detect.py --weights best.pt --source rtsp://192.168.1.10:554/stream

Press 'q' to quit the live view.
"""

import argparse
import time

import cv2
from ultralytics import YOLO

from alert import AlertManager

BOX_COLORS = {
    "fire": (0, 0, 255),    # red (BGR)
    "smoke": (128, 128, 128),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time fire/smoke detection")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained .pt weights")
    parser.add_argument("--source", type=str, default="0",
                         help="0 for webcam, or path/URL to video/image/RTSP stream")
    parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--alert-cooldown", type=float, default=10.0,
                         help="Seconds between repeat alerts")
    parser.add_argument("--sound", type=str, default=None,
                         help="Optional path to an alarm .mp3/.wav file")
    parser.add_argument("--save", type=str, default=None,
                         help="Optional path to save annotated output video (e.g. out.mp4)")
    parser.add_argument("--no-display", action="store_true",
                         help="Run headless (no cv2.imshow window), useful on servers")
    return parser.parse_args()


def open_source(source: str):
    # '0', '1', etc. -> webcam index; otherwise treat as file path / URL
    cam_index = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    return cap


def draw_detections(frame, boxes, names):
    fire_or_smoke_seen = []
    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        color = BOX_COLORS.get(label, (0, 255, 0))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {conf:.2f}"
        cv2.putText(frame, text, (x1, max(y1 - 8, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if label in ("fire", "smoke"):
            fire_or_smoke_seen.append((label, conf))

    return fire_or_smoke_seen


def main():
    args = parse_args()

    model = YOLO(args.weights)
    names = model.names

    cap = open_source(args.source)
    alert_mgr = AlertManager(cooldown_seconds=args.alert_cooldown, sound_path=args.sound)

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.save, fourcc, fps, (w, h))

    prev_time = time.time()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(
                frame, conf=args.conf, imgsz=args.imgsz, verbose=False
            )[0]

            detections = draw_detections(frame, results.boxes, names)
            for label, conf in detections:
                alert_mgr.maybe_alert(frame, label, conf)

            # FPS overlay
            now = time.time()
            fps_display = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(frame, f"FPS: {fps_display:.1f}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if writer:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow("Fire & Smoke Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
