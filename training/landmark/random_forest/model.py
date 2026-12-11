import sys
from pathlib import Path

import joblib
import numpy as np
import sklearn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from preprocessing.crop_hand import landmark_features
from training.landmark.random_forest.config import MODEL_PATH


def load_model(path=None):
    model_path = Path(path) if path is not None else MODEL_PATH
    bundle = joblib.load(model_path)
    saved_version = bundle.get("sklearn_version")
    if saved_version != sklearn.__version__:
        print(
            f"Warning: saved model used scikit-learn {saved_version}, "
            f"but installed version is {sklearn.__version__}."
        )
    bundle["model"].n_jobs = 1
    return bundle


def predict(model_bundle, points):
    hand = np.asarray(points, dtype=np.float32).reshape(21, 3)
    features = landmark_features(hand).reshape(1, -1)
    probabilities = model_bundle["model"].predict_proba(features)[0]
    best_index = int(np.argmax(probabilities))
    letter = str(model_bundle["classes"][best_index])
    confidence = float(probabilities[best_index])
    return letter, confidence
