"""Both classifiers use the same hand detection for each video frame."""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from preprocessing.crop_hand import crop_box, find_landmarks, hand_box
from training.landmark.random_forest.v2 import predict as forest

IMAGE_DIR = Path(__file__).resolve().parents[1] / "models/image/mobilenet_v2"


@lru_cache(maxsize=1)
def image_model():
    import keras
    import tensorflow as tf

    labels = json.loads((IMAGE_DIR / "labels.json").read_text())
    model = keras.models.load_model(IMAGE_DIR / "model.keras", compile=False)
    if model.output_shape[-1] != len(labels):
        raise ValueError("Image model and labels do not match")

    @tf.function(input_signature=[tf.TensorSpec((1, 224, 224, 3), tf.float32)])
    def infer(batch):
        return model(batch, training=False)

    return infer, labels


@lru_cache(maxsize=1)
def landmark_model():
    return forest.load_model()


def predict(crop_rgb):
    infer, labels = image_model()
    scores = infer(crop_rgb[None].astype(np.float32)).numpy()[0]
    index = int(scores.argmax())
    return labels[index], float(scores[index])


def pointer(points, width, height):
    # Straightness is independent of in-plane hand rotation.
    base, joint, tip = points[[5, 6, 8], :2]
    length = np.linalg.norm(joint - base) + np.linalg.norm(tip - joint)
    extended = length > 0 and np.linalg.norm(tip - base) > 0.91 * length
    landmarks = (points[:, :2] / [width, height]).round(5).tolist()
    return {"tip": landmarks[8], "extended": bool(extended), "landmarks": landmarks}


def classify(frame, mode, tracking_only=False):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    points = find_landmarks(rgb, retry=False)
    if points is None:
        return None
    height, width = rgb.shape[:2]
    hand = pointer(points, width, height)
    if tracking_only:
        return {**hand, "letter": None, "confidence": 0, "box": None}
    box = hand_box(points, height, width)
    if mode == "image":
        crop = crop_box(rgb, box)
        if crop is None:
            return None
        letter, confidence = predict(crop)
    elif mode == "forest":
        # Match extract_landmarks.py before the forest's wrist normalization.
        letter, confidence = forest.predict(landmark_model(), points / [width, height, width])
    else:
        raise ValueError("Unknown model")
    return {**hand, "letter": letter, "confidence": confidence, "box": box}
