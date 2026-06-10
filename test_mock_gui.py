import sys
import os

# Create dummy input video
os.makedirs('input_videos', exist_ok=True)
if not os.path.exists('input_videos/test.mp4'):
    import cv2
    import numpy as np
    out = cv2.VideoWriter('input_videos/test.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 30, (640, 480))
    for i in range(10):
        out.write(np.zeros((480, 640, 3), dtype=np.uint8))
    out.release()
