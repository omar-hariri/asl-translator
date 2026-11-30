"""Role 2: detect the hand with MediaPipe and return a square crop.
Contract: 224x224 RGB, square, 25% margin. Used by training AND the app."""
import numpy as np


def crop_hand(image_rgb: np.ndarray, margin=0.25, size=224):
    """Returns the cropped hand image, or None if no hand is found."""
    raise NotImplementedError("Role 2: implement with mediapipe Hands")
