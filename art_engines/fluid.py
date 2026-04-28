# art_engines/fluid.py
import cv2
import numpy as np
from art_engines.base import BaseEngine

class FluidEngine(BaseEngine):
    def __init__(self, width, height):
        super().__init__(width, height)
        self.N = 12000
        self.px = np.random.uniform(0, width,  self.N).astype(np.float32)
        self.py = np.random.uniform(0, height, self.N).astype(np.float32)
        self.vx = np.random.uniform(-1, 1, self.N).astype(np.float32)
        self.vy = np.random.uniform(-1, 1, self.N).astype(np.float32)
        self.life = np.random.uniform(0, 1, self.N).astype(np.float32)
        self.trail = np.zeros((height, width, 3), dtype=np.float32)
        self.tick = 0
        self.hand_map = np.zeros((height, width), dtype=np.float32)

    def _build_hand_map(self, hand_points, hand_motion):
        # Paint a soft influence map around hand landmarks
        hmap = np.zeros((self.height, self.width), dtype=np.float32)
        if not hand_points:
            # Fade out gradually if no hands detected
            self.hand_map *= 0.9
            return
        for (x, y) in hand_points:
            if 0 <= x < self.width and 0 <= y < self.height:
                cv2.circle(hmap, (x, y), 40, 1.0, -1)
        hmap = cv2.GaussianBlur(hmap, (61, 61), 0)
        # Smooth transition
        self.hand_map = self.hand_map * 0.4 + hmap * 0.6

    def update_full(self, hand_points, hand_motion):
        W, H = self.width, self.height
        self.tick += 1
        t = self.tick * 0.02

        self._build_hand_map(hand_points, hand_motion)

        # Gradient of hand map — particles flow along hand edges/movement
        gx = cv2.Sobel(self.hand_map, cv2.CV_32F, 1, 0, ksize=21)
        gy = cv2.Sobel(self.hand_map, cv2.CV_32F, 0, 1, ksize=21)

        # Turbulence
        xs = self.px * 0.004
        ys = self.py * 0.004
        angle = (np.sin(xs + t) * np.cos(ys + t * 0.6) +
                 np.sin(xs * 2.1 + t * 1.3) * 0.5) * np.pi * 2
        turb_x = np.cos(angle) * 1.2
        turb_y = np.sin(angle) * 1.2

        xi = np.clip(self.px.astype(np.int32), 0, W - 1)
        yi = np.clip(self.py.astype(np.int32), 0, H - 1)

        hand_v = self.hand_map[yi, xi]  # influence at particle position
        gx_v   = gx[yi, xi]
        gy_v   = gy[yi, xi]

        # Attraction toward hand + flow along edges + turbulence
        attract_strength = 5.0 + hand_motion * 0.3
        force_x = turb_x + gx_v * attract_strength
        force_y = turb_y + gy_v * attract_strength

        # Extra burst when hand moves fast
        if hand_motion > 5:
            burst = min(hand_motion * 0.1, 2.0)
            force_x += np.random.uniform(-burst, burst, self.N)
            force_y += np.random.uniform(-burst, burst, self.N)

        self.vx = self.vx * 0.90 + force_x * 0.20
        self.vy = self.vy * 0.90 + force_y * 0.20

        # Speed cap
        spd = np.sqrt(self.vx**2 + self.vy**2) + 1e-6
        cap = 8.0
        over = spd > cap
        self.vx[over] = self.vx[over] / spd[over] * cap
        self.vy[over] = self.vy[over] / spd[over] * cap

        # Move
        self.px = (self.px + self.vx) % W
        self.py = (self.py + self.vy) % H

        # Age & respawn
        self.life -= 0.003
        dead = self.life <= 0
        nd = dead.sum()
        if nd:
            self.px[dead] = np.random.uniform(0, W, nd)
            self.py[dead] = np.random.uniform(0, H, nd)
            self.vx[dead] = np.random.uniform(-1, 1, nd)
            self.vy[dead] = np.random.uniform(-1, 1, nd)
            self.life[dead] = np.random.uniform(0.6, 1.0, nd)

        # Fade trail
        self.trail *= 0.82

        # Draw — vectorized
        xi = np.clip(self.px.astype(np.int32), 0, W - 1)
        yi = np.clip(self.py.astype(np.int32), 0, H - 1)
        hand_v = self.hand_map[yi, xi]
        spd_v  = np.sqrt(self.vx**2 + self.vy**2) / cap

        # Only draw particles near hand influence zone
        vis = hand_v > 0.05
        xi_v = xi[vis]
        yi_v = yi[vis]
        s    = spd_v[vis]
        l    = self.life[vis]
        hv   = hand_v[vis]

        bright = l * hv * (0.6 + s * 0.6)

        # Blue → cyan → white
        r_ch = s * 0.5  * bright
        g_ch = s * 0.9  * bright
        b_ch = (0.6 + s * 0.4) * bright

        np.add.at(self.trail[:, :, 0], (yi_v, xi_v), r_ch)
        np.add.at(self.trail[:, :, 1], (yi_v, xi_v), g_ch)
        np.add.at(self.trail[:, :, 2], (yi_v, xi_v), b_ch)
        np.clip(self.trail, 0, 1, out=self.trail)

        canvas = (self.trail * 255).astype(np.uint8)

        # Glow bloom
        blur1 = cv2.GaussianBlur(canvas, (21, 21), 0)
        blur2 = cv2.GaussianBlur(canvas, (7,  7),  0)
        canvas = np.clip(
            canvas.astype(np.int32) + blur1.astype(np.int32) * 0.7 + blur2.astype(np.int32) * 0.4,
            0, 255
        ).astype(np.uint8)

        self.canvas = canvas

    def update(self, landmarks, motion, frame):
        pass

    def render(self):
        return self.canvas