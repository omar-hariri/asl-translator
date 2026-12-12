import numpy as np

from preprocessing.crop_hand import landmark_features
from training.landmark.random_forest.data import build_features as build_v1_features
from training.landmark.random_forest.v2.config import (
    AUGMENTED_COPIES,
    LANDMARK_NOISE_STD,
    ROTATION_MAX_DEGREES,
    SEED,
)


BASE_FEATURE_VERSION = "v1_landmark_features"
FINGERTIP_FEATURE_VERSION = "fingertip_distances"
ANGLE_FEATURE_VERSION = "fingertip_distances+joint_angles"


def normalize(points):
    """Use the unchanged v1 wrist-relative, scale-normalized feature function."""
    return landmark_features(points)


def fingertip_distances(features):
    points = np.asarray(features, dtype=np.float32).reshape(-1, 21, 3)
    fingertips = points[:, [4, 8, 12, 16, 20], :]
    values = []
    for left in range(5):
        for right in range(left + 1, 5):
            values.append(np.linalg.norm(fingertips[:, left] - fingertips[:, right], axis=1))
    for tip in range(5):
        values.append(np.linalg.norm(fingertips[:, tip] - points[:, 0], axis=1))
    return np.column_stack(values).astype(np.float32)


def joint_angles(features):
    points = np.asarray(features, dtype=np.float32).reshape(-1, 21, 3)
    finger_chains = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
                     (13, 14, 15, 16), (17, 18, 19, 20))
    angles = []
    for chain in finger_chains:
        for joint in (1, 2):
            center = points[:, chain[joint]]
            first = points[:, chain[joint - 1]] - center
            second = points[:, chain[joint + 1]] - center
            denominator = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
            cosine = np.divide(
                np.sum(first * second, axis=1),
                denominator,
                out=np.ones_like(denominator),
                where=denominator > 1e-8,
            )
            angles.append(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return np.column_stack(angles).astype(np.float32)


def add_feature_set(base_features, feature_version):
    base = np.asarray(base_features, dtype=np.float32).reshape(-1, 63)
    if feature_version == BASE_FEATURE_VERSION:
        return base
    distances = fingertip_distances(base)
    if feature_version == FINGERTIP_FEATURE_VERSION:
        return np.column_stack((base, distances)).astype(np.float32)
    if feature_version == ANGLE_FEATURE_VERSION:
        return np.column_stack((base, distances, joint_angles(base))).astype(np.float32)
    raise ValueError(f"Unknown feature version: {feature_version}")


def features_for_hand(points, feature_version=BASE_FEATURE_VERSION):
    base = normalize(points).reshape(1, -1)
    return add_feature_set(base, feature_version)[0]


def features_for_batch(points, feature_version=BASE_FEATURE_VERSION):
    base = features_for_batch_base(points)
    return add_feature_set(base, feature_version)


def features_for_batch_base(points):
    return build_v1_features(points)


def augment_training(points, seed=SEED):
    """Return originals plus at most two wrist-centered rotation/noise copies."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 21, 3)
    rng = np.random.default_rng(seed)
    copies = np.repeat(points[np.newaxis, ...], AUGMENTED_COPIES, axis=0)
    angles = np.deg2rad(
        rng.uniform(-ROTATION_MAX_DEGREES, ROTATION_MAX_DEGREES, size=(AUGMENTED_COPIES, len(points)))
    )
    relative = copies[:, :, :, :2] - copies[:, :, :1, :2]
    cosines = np.cos(angles)[:, :, np.newaxis]
    sines = np.sin(angles)[:, :, np.newaxis]
    x = relative[..., 0].copy()
    y = relative[..., 1].copy()
    copies[:, :, :, 0] = copies[:, :, :1, 0] + cosines * x - sines * y
    copies[:, :, :, 1] = copies[:, :, :1, 1] + sines * x + cosines * y
    copies += rng.normal(0.0, LANDMARK_NOISE_STD, size=copies.shape).astype(np.float32)
    augmented = copies.reshape(-1, 21, 3)
    return np.concatenate((points, augmented), axis=0)
