import cv2
import os
from pathlib import Path

# Korenska mapa projekta (vse poti so relativne nanjo)
ROOT = Path(__file__).resolve().parents[1]


video_path = str(ROOT / "kalibracija/kalibracija kamere.mp4")
output_dir = "frames"

os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)
frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imwrite(f"{output_dir}/frame_{frame_idx:05d}.jpg", frame)
    frame_idx += 1

cap.release()