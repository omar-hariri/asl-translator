import pandas as pd

from training.landmark.random_forest.data import load_csv as load_v1_csv
from training.landmark.random_forest.v2.config import (
    COORDINATE_COLUMNS,
    TRAIN_CSV,
)
from training.landmark.random_forest.v2.preprocessing import features_for_batch as preprocess_batch


def load_training_data(path=TRAIN_CSV):
    frame = pd.read_csv(path, nrows=0)
    expected = ["Class", "Filename", *COORDINATE_COLUMNS]
    if frame.columns.tolist() != expected:
        raise ValueError(
            "Unexpected landmark CSV columns or order. Expected Class, Filename, "
            "then x0,y0,z0 through x20,y20,z20."
        )
    labels, filenames, points = load_v1_csv(path)
    return labels, filenames, points


def build_features(points, feature_version="v1_landmark_features"):
    return preprocess_batch(points, feature_version)
