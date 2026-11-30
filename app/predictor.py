"""Contract: predict(crop_rgb) -> (letter, confidence).
Role 5 uses this dummy until Role 3 delivers models/model.keras.
Role 3: replace the body with the real model call."""
import numpy as np


def predict(crop_rgb: np.ndarray):
    """crop_rgb: 224x224x3 uint8 image. Returns (letter, confidence)."""
    return "A", 0.99
