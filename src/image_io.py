import cv2
import numpy as np


def load_rgb(path) -> np.ndarray:
    """Load an image file as an RGB array of shape (height, width, 3)."""
    img = cv2.imread(str(path))             # OpenCV loads in BGR order
    if img is None:                          # imread fails silently on a bad path
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)