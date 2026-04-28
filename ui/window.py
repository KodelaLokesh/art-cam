# ui/window.py
import cv2
import numpy as np

def draw_hud(frame, engine_name, motion, recording):
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Bottom bar
    cv2.rectangle(overlay, (0, h - 50), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    cv2.putText(frame, f"Engine: {engine_name}", (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(frame, f"Motion: {motion:.1f}", (250, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 1)
    cv2.putText(frame, "[E] Switch  [S] Save  [Q] Quit", (450, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    if recording:
        cv2.circle(frame, (w - 20, 20), 8, (0, 0, 255), -1)

    return frame