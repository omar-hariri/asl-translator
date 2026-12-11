import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from preprocessing.crop_hand import landmark_features
from training.landmark.random_forest.config import SEED, TRAIN_CSV, VAL_SIZE


CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def load_csv(path):
    frame = pd.read_csv(path)
    if frame.isna().any().any():
        raise ValueError(f"Missing values found in {path}")

    required = ["Class", "Filename"]
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")

    labels = frame["Class"].astype(str).to_numpy()
    filenames = frame["Filename"].astype(str).to_numpy()
    unique = set(labels)
    if unique != set(CLASSES):
        raise ValueError(
            f"Expected exactly classes A-Z, found {len(unique)} classes: {sorted(unique)}"
        )

    coordinate_columns = [name for name in frame.columns if name not in required]
    if len(coordinate_columns) != 63:
        raise ValueError(f"Expected 63 coordinate columns, found {len(coordinate_columns)}")

    raw = frame[coordinate_columns].to_numpy(dtype=np.float32)
    if not np.isfinite(raw).all():
        raise ValueError(f"Non-finite coordinates found in {path}")

    raw = raw.reshape(-1, 21, 3)
    print(f"Loaded {len(frame)} rows from {path}")
    print("Rows per class:")
    counts = pd.Series(labels).value_counts().reindex(CLASSES, fill_value=0)
    for label, count in counts.items():
        print(f"  {label}: {count}")

    return labels, filenames, raw


def build_features(points):
    points = np.asarray(points, dtype=np.float32)
    features = np.empty((len(points), 63), dtype=np.float32)
    for i, hand in enumerate(points):
        features[i] = landmark_features(hand)
        if (i + 1) % 10000 == 0 or i + 1 == len(points):
            print(f"Built features: {i + 1}/{len(points)}")

    if not np.isfinite(features).all():
        raise ValueError("landmark_features produced NaN or infinite values")
    return features


def split_train_val(features, labels, seed=SEED, val_size=VAL_SIZE):
    return train_test_split(
        features,
        labels,
        test_size=val_size,
        random_state=seed,
        shuffle=True,
        stratify=labels,
    )


def check_features(features, raw_points, labels):
    if not np.isfinite(features).all():
        raise ValueError("Training feature array contains NaN or infinite values")

    above_two_rows = np.any(np.abs(features) > 2.0, axis=1)
    print(f"Rows with any feature absolute value above 2: {np.sum(above_two_rows)}")
    print("Rows above 2 by class:")
    counts = pd.Series(labels[above_two_rows]).value_counts().reindex(CLASSES, fill_value=0)
    for label, count in counts.items():
        print(f"  {label}: {count}")

    print(
        "Feature report: "
        f"minimum={features.min():.8f}, "
        f"maximum={features.max():.8f}, "
        f"mean={features.mean():.8f}"
    )

    hand = np.asarray(raw_points, dtype=np.float32).reshape(21, 3)
    original = landmark_features(hand)

    shifted = hand.copy()
    shifted[:, :2] += 0.2
    shifted_features = landmark_features(shifted)
    shift_difference = np.max(np.abs(original - shifted_features))

    scaled = hand.copy()
    wrist = hand[0].copy()
    scaled = wrist + 1.5 * (hand - wrist)
    scaled_features = landmark_features(scaled)
    scale_difference = np.max(np.abs(original - scaled_features))

    if shift_difference >= 1e-5:
        print(f"Shift test failed: maximum difference={shift_difference:.8f}")
    else:
        print(f"Shift test passed: maximum difference={shift_difference:.8f}")

    if scale_difference >= 1e-5:
        print(f"Scale test failed: maximum difference={scale_difference:.8f}")
    else:
        print(f"Scale test passed: maximum difference={scale_difference:.8f}")

    if shift_difference >= 1e-5:
        raise ValueError(f"Shift test failed: maximum difference {shift_difference:.8f}")
    if scale_difference >= 1e-5:
        raise ValueError(f"Scale test failed: maximum difference {scale_difference:.8f}")


def main():
    labels, filenames, raw = load_csv(TRAIN_CSV)
    features = build_features(raw)

    train_features, val_features, train_labels, val_labels = split_train_val(features, labels)
    print(f"Raw shape: {raw.shape}")
    print(f"Feature shape: {features.shape}")
    print(f"Train shape: {train_features.shape}")
    print(f"Validation shape: {val_features.shape}")

    train_class_counts = pd.Series(train_labels).value_counts().reindex(CLASSES, fill_value=0)
    val_class_counts = pd.Series(val_labels).value_counts().reindex(CLASSES, fill_value=0)
    print("Train and validation rows per class:")
    for label in CLASSES:
        print(f"  {label}: train={train_class_counts[label]}, val={val_class_counts[label]}")

    check_features(features, raw[0], labels)


if __name__ == "__main__":
    main()
