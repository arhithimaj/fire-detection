"""
alert.py
Lightweight alert helper for the fire detection system.

Handles:
- Cooldown so we don't spam alerts every single frame a fire is visible
- Console + log-file alert
- Optional local sound alarm (safe no-op if 'playsound' or the audio file
  isn't available, so the detector never crashes because of this)
- Optional snapshot saving of the frame that triggered the alert
"""

import time
import logging
from pathlib import Path

import cv2

LOG_FILE = Path("fire_alerts.log")
SNAPSHOT_DIR = Path("alert_snapshots")
SNAPSHOT_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
)


class AlertManager:
    def __init__(self, cooldown_seconds: float = 10.0, sound_path: str | None = None):
        self.cooldown_seconds = cooldown_seconds
        self.sound_path = sound_path
        self._last_alert_time = 0.0

    def _play_sound(self):
        if not self.sound_path:
            return
        try:
            from playsound import playsound
            playsound(self.sound_path, block=False)
        except Exception as e:
            logging.info(f"Sound alert skipped ({e})")

    def maybe_alert(self, frame, label: str, confidence: float) -> bool:
        """
        Fires an alert if enough time has passed since the last one.
        Returns True if an alert was actually raised this call.
        """
        now = time.time()
        if now - self._last_alert_time < self.cooldown_seconds:
            return False

        self._last_alert_time = now
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        message = f"ALERT: {label} detected (confidence={confidence:.2f}) at {timestamp}"

        print(f"\a{message}")  # \a = terminal bell
        logging.info(message)

        snapshot_path = SNAPSHOT_DIR / f"{label}_{timestamp}.jpg"
        cv2.imwrite(str(snapshot_path), frame)

        self._play_sound()
        return True
