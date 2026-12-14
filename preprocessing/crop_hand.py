import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"

detectors = {}
last_frame_ms = 0


def get_detector(conf=0.5, mode=vision.RunningMode.IMAGE):
    if (conf, mode) not in detectors:
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes()),
            running_mode=mode,
            num_hands=1,
            min_hand_detection_confidence=conf,
            min_hand_presence_confidence=conf,
            min_tracking_confidence=conf,
        )
        detectors[conf, mode] = vision.HandLandmarker.create_from_options(options)
    return detectors[conf, mode]


def brighten(img, gamma=0.5):
    table = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
    return cv2.LUT(img, table)


def to_mp_image(img):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img))


def to_points(result, img):
    if not result.hand_landmarks:
        return None
    h, w = img.shape[:2]
    return np.array([[p.x * w, p.y * h, p.z * w] for p in result.hand_landmarks[0]])


def detect(img, conf=0.5):
    return to_points(get_detector(conf).detect(to_mp_image(img)), img)


def track_landmarks(frame_rgb, conf=0.3):
    global last_frame_ms
    last_frame_ms = max(last_frame_ms + 1, int(time.monotonic() * 1000))
    tracker = get_detector(conf, vision.RunningMode.VIDEO)
    return to_points(tracker.detect_for_video(to_mp_image(frame_rgb), last_frame_ms), frame_rgb)


def big_enough(points, h, w, min_size=0.3):
    return np.ptp(points[:, :2], axis=0).max() >= min_size * min(h, w)


def find_landmarks(image_rgb, retry=True):
    h, w = image_rgb.shape[:2]
    points = detect(image_rgb)

    if points is None and retry:
        pad = int(0.3 * max(h, w))
        padded = cv2.copyMakeBorder(image_rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        points = detect(padded)
        if points is None:
            points = detect(brighten(padded))
        if points is not None:
            points[:, :2] -= pad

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

    return points


def hand_box(points, h, w, margin=0.25):
    xs, ys = points[:, 0], points[:, 1]
    cx = (xs.min() + xs.max()) / 2
    cy = (ys.min() + ys.max()) / 2
    side = max(np.ptp(xs), np.ptp(ys)) * (1 + 2 * margin)
    side = int(min(side, h, w))
    x1 = int(np.clip(cx - side / 2, 0, w - side))
    y1 = int(np.clip(cy - side / 2, 0, h - side))
    return x1, y1, x1 + side, y1 + side


def find_hand_box(image_rgb, margin=0.25, retry=True):
    points = find_landmarks(image_rgb, retry)
    if points is None:
        return None
    return hand_box(points, *image_rgb.shape[:2], margin)


def crop_box(image_rgb, box, size=224):
    x1, y1, x2, y2 = box
    crop = image_rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    interp = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_CUBIC
    return cv2.resize(crop, (size, size), interpolation=interp)


def crop_hand(image_rgb, margin=0.25, size=224, retry=True):
    box = find_hand_box(image_rgb, margin, retry)
    if box is None:
        return None
    return crop_box(image_rgb, box, size)


def landmark_features(points):
    p = np.asarray(points, dtype=np.float32).reshape(21, 3)
    p = p - p[0]
    scale = np.linalg.norm(p[:, :2], axis=1).max()
    if scale > 0:
        p = p / scale
    return p.flatten()
