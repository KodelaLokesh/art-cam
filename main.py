# main.py
import cv2
import numpy as np
from camera.capture import CameraCapture
from vision.tracker import PoseTracker
from art_engines.glitch import GlitchEngine
from art_engines.fluid import FluidEngine
from ui.window import draw_hud
from utils.config import WIDTH, HEIGHT

ENGINE_NAMES = ["Depth Dots", "Fluid Particles"]

def main():
    cam = CameraCapture()
    cam.start()

    tracker = PoseTracker()
    glitch = GlitchEngine(WIDTH, HEIGHT)
    fluid  = FluidEngine(WIDTH, HEIGHT)
    engines = [glitch, fluid]
    engine_idx = 0

    cv2.namedWindow("VisualCam", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("VisualCam", WIDTH, HEIGHT)
    save_count = 0

    while True:
        frame = cam.get_frame()
        if frame is None:
            continue

        frame = cv2.resize(frame, (WIDTH, HEIGHT))
        Depth_map 
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('e'):
            engine_idx = (engine_idx + 1) % len(engines)
            print(f"Switched to: {ENGINE_NAMES[engine_idx]}")
        elif key == ord('s'):
            filename = f"frame_{save_count:04d}.png"
            cv2.imwrite(filename, display)
            save_count += 1

    cam.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()