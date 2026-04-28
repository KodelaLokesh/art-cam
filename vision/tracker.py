# vision/tracker.py
import cv2
import numpy as np
import urllib.request
import os

def _download(url, path):
    if not os.path.exists(path):
        print(f"Downloading {path}...")
        urllib.request.urlretrieve(url, path)
        print("Done.")

class PoseTracker:
    def __init__(self):
        import mediapipe as mp

        _download(
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
            "hand_landmarker.task"
        )

        # Depth model for dots engine
        print("Loading Depth Anything model...")
        from transformers import pipeline
        self.depth_pipe = pipeline(
            task="depth-estimation",
            model="depth-anything/Depth-Anything-V2-Small-hf"
        )
        print("Ready.")

        # Hand landmarker
        self.hand_detector = mp.tasks.vision.HandLandmarker.create_from_options(
            mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path="hand_landmarker.task"),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_hands=2
            )
        )

        self.prev_depth = None
        self.prev_hand_pts = []

    def process(self, frame):
        import mediapipe as mp
        from PIL import Image

        h, w = frame.shape[:2]

        # Depth for dots engine
        small = cv2.resize(frame, (320, 240))
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_small)
        result = self.depth_pipe(pil_img)
        depth = np.array(result["depth"], dtype=np.float32)
        d_min, d_max = depth.min(), depth.max()
        if d_max > d_min:
            depth = (depth - d_min) / (d_max - d_min)

        motion = 0.0
        if self.prev_depth is not None:
            motion = float(np.mean(np.abs(depth - self.prev_depth)) * 100)
        self.prev_depth = depth.copy()

        # Hand detection
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        hand_result = self.hand_detector.detect(mp_img)

        hand_points = []  # list of (x, y) pixel coords for all hand landmarks
        if hand_result.hand_landmarks:
            for hand in hand_result.hand_landmarks:
                for lm in hand:
                    hand_points.append((int(lm.x * w), int(lm.y * h)))

        # Hand motion
        hand_motion = 0.0
        if self.prev_hand_pts and hand_points:
            n = min(len(hand_points), len(self.prev_hand_pts))
            diffs = [np.hypot(hand_points[i][0] - self.prev_hand_pts[i][0],
                              hand_points[i][1] - self.prev_hand_pts[i][1])
                     for i in range(n)]
            hand_motion = float(np.mean(diffs))
        self.prev_hand_pts = hand_points

        return depth, motion, hand_points, hand_motion