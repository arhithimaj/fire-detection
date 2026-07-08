# AI-Based Fire Detection using YOLO & OpenCV

Real-time fire and smoke detection from a webcam, video file, or RTSP stream,
built on a YOLOv8 object detector with an OpenCV rendering/alert layer.

## Project structure
```
fire_detection_yolo/
├── train.py          # fine-tune YOLOv8 on your fire/smoke dataset
├── detect.py         # real-time inference + bounding boxes + alerts
├── alert.py          # alert manager: cooldown, logging, snapshots, sound
├── data.yaml         # dataset config for training
├── requirements.txt
└── README.md
```

## 1. Setup
```bash
pip install -r requirements.txt
```

## 2. Get a dataset
You need labeled fire/smoke images in YOLO format. Fastest path: go to
Roboflow Universe and search "fire detection" or "fire and smoke detection" —
several public datasets there export directly in YOLOv8 format. Download and
arrange as:
```
dataset/
  images/train/*.jpg
  images/val/*.jpg
  labels/train/*.txt
  labels/val/*.txt
```
Then point `data.yaml`'s `path:` at that `dataset/` folder.

## 3. Train
```bash
python train.py --data data.yaml --epochs 60 --imgsz 640 --model yolov8n.pt
```
- `yolov8n.pt` (nano) trains fast, good for a first pass / CPU.
- Swap to `yolov8s.pt` for better accuracy if you have a GPU.
- Best weights land at `runs/detect/fire_detector/weights/best.pt`.

## 4. Run real-time detection
```bash
# Webcam
python detect.py --weights runs/detect/fire_detector/weights/best.pt --source 0

# Video file
python detect.py --weights best.pt --source sample_video.mp4

# RTSP camera
python detect.py --weights best.pt --source rtsp://<ip>:554/stream
```
Press `q` to close the live window. Add `--save out.mp4` to save the
annotated output, or `--no-display` to run headless on a server.

## How it works
1. **YOLOv8** scans each frame and outputs bounding boxes + class + confidence
   for "fire" and "smoke".
2. **OpenCV** draws the boxes/labels on the frame and shows the live feed
   (or writes to a video file).
3. **AlertManager** (`alert.py`) triggers when fire/smoke is detected above
   the confidence threshold:
   - Logs the event with a timestamp to `fire_alerts.log`
   - Saves a snapshot of the triggering frame to `alert_snapshots/`
   - Optionally plays a local alarm sound
   - Uses a cooldown (default 10s) so one ongoing fire doesn't spam alerts
     every frame

## Tuning tips
- Raise `--conf` (e.g. 0.6) if you get false positives on sunsets/orange
  lighting; lower it if real fires are being missed.
- More epochs and a larger base model (`yolov8s`/`yolov8m`) generally improve
  accuracy at the cost of speed — balance based on whether you're running
  on CPU or GPU.
- For a real deployment, add an email/SMS branch inside `AlertManager._play_sound`
  style hook (e.g. via `smtplib` or a Twilio API call).

## Verified
The full pipeline (model load → inference → drawing → alerting → headless
video save) was smoke-tested end-to-end with a placeholder YOLOv8n model and
runs cleanly. Once you train on a real fire/smoke dataset, just point
`--weights` at your `best.pt`.
