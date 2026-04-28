# art_engines/glitch.py
import cv2
import numpy as np
from art_engines.base import BaseEngine

class GlitchEngine(BaseEngine):
    def __init__(self, width, height):
        super().__init__(width, height)
        self.dot_spacing = 10
        self.smooth_depth = None

    def update_full(self, depth_map, motion, frame):
        h, w = self.height, self.width

        # Resize depth map to full resolution
        depth_full = cv2.resize(depth_map, (w, h), interpolation=cv2.INTER_LINEAR)

        # Smooth depth over time to reduce flicker
        if self.smooth_depth is None:
            self.smooth_depth = depth_full
        else:
            self.smooth_depth = cv2.addWeighted(self.smooth_depth, 0.4, depth_full, 0.6, 0)

        canvas = np.zeros((h, w, 3), dtype=np.uint8)

        spacing = self.dot_spacing

        for cy in range(spacing // 2, h, spacing):
            for cx in range(spacing // 2, w, spacing):
                d = float(self.smooth_depth[cy, cx])

                # Only draw dots where depth is significant
                if d < 0.08:
                    continue

                # Dot size: 1px (far) to 6px (very close)
                radius = max(1, int(1 + d * 5.5))

                # Brightness: dim far, blazing close
                brightness = int(30 + d * 225)
                brightness = min(255, brightness)

                # Color: deep green far, bright lime/white close
                green = brightness
                blue  = int(brightness * d * 0.25)
                red   = int(brightness * d * 0.1)
                color = (blue, green, red)

                cv2.circle(canvas, (cx, cy), radius, color, -1)

                # Inner highlight on close dots
                if radius >= 3:
                    inner = (
                        min(255, blue + 40),
                        min(255, green + 50),
                        min(255, red + 20)
                    )
                    cv2.circle(canvas, (cx, cy), max(1, radius - 1), inner, -1)

        # Glow bloom
        g = canvas[:, :, 1].astype(np.float32)
        g_blur = cv2.GaussianBlur(g, (11, 11), 0)
        canvas[:, :, 1] = np.clip(g + g_blur * 0.5, 0, 255).astype(np.uint8)
        b = canvas[:, :, 0].astype(np.float32)
        b_blur = cv2.GaussianBlur(b, (7, 7), 0)
        canvas[:, :, 0] = np.clip(b + b_blur * 0.4, 0, 255).astype(np.uint8)

        self.canvas = canvas

    def update(self, landmarks, motion, frame):
        pass

    def render(self):
        return self.canvas