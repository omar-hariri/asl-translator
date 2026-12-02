from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"

detectors = {}


def get_detector(conf=0.5):
    if conf not in detectors:
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=conf,
            min_hand_presence_confidence=conf,
        )
        detectors[conf] = vision.HandLandmarker.create_from_options(options)
    return detectors[conf]


def brighten(img, gamma=0.5):
    table = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
    return cv2.LUT(img, table)


def detect(img, conf=0.5):
    result = get_detector(conf).detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
    if not result.hand_landmarks:
        return None
    h, w = img.shape[:2]
    xs = np.array([p.x for p in result.hand_landmarks[0]]) * w
    ys = np.array([p.y for p in result.hand_landmarks[0]]) * h
    return xs, ys


def big_enough(points, h, w, min_size=0.3):
    xs, ys = points
    return max(np.ptp(xs), np.ptp(ys)) >= min_size * min(h, w)


def find_hand_box(image_rgb, margin=0.25, retry=True):
    h, w = image_rgb.shape[:2]
    points = detect(image_rgb)

    if points is None and retry:
        pad = int(0.3 * max(h, w))
        padded = cv2.copyMakeBorder(image_rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        points = detect(padded) or detect(brighten(padded))
        if points is not None:
            points = (points[0] - pad, points[1] - pad)

    if points is None and retry:
        points = detect(brighten(image_rgb))

    if points is None and retry:
        dark = brighten(image_rgb, 0.35)
        for conf in (0.2, 0.1):
            points = detect(image_rgb, conf)
            if points is None or not big_enough(points, h, w):
                points = detect(dark, conf)
            if points is not None and big_enough(points, h, w):
                break
            points = None

    if points is None:
        return None

    xs, ys = points
    cx = (xs.min() + xs.max()) / 2
    cy = (ys.min() + ys.max()) / 2
    side = max(np.ptp(xs), np.ptp(ys)) * (1 + 2 * margin)
    side = int(min(side, h, w))
    x1 = int(np.clip(cx - side / 2, 0, w - side))
    y1 = int(np.clip(cy - side / 2, 0, h - side))
    return x1, y1, x1 + side, y1 + side


def crop_hand(image_rgb, margin=0.25, size=224, retry=True):
    box = find_hand_box(image_rgb, margin, retry)
    if box is None:
        return None

    x1, y1, x2, y2 = box
    crop = image_rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    interp = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_CUBIC
    return cv2.resize(crop, (size, size), interpolation=interp)
