# art_engines/base.py
import numpy as np

class BaseEngine:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)

    def update(self, landmarks, motion, frame):
        raise NotImplementedError

    def render(self):
        raise NotImplementedError

    def reset(self):
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)