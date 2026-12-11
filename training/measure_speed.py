import sys
import time
from pathlib import Path

from preprocessing.crop_hand import landmark_features
from training.landmark.random_forest.config import MODEL_PATH, TRAIN_CSV
from training.landmark.random_forest.data import build_features, load_csv
from training.landmark.random_forest.model import load_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    bundle = load_model(MODEL_PATH)
    model = bundle["model"]
    model.n_jobs = 1

    labels, filenames, raw = load_csv(TRAIN_CSV)
    features = build_features(raw)
    repeats = 1000

    model.predict(features[[0]])
    start = time.perf_counter()
    for i in range(repeats):
        model.predict(features[[i % len(features)]])
    predict_ms = (time.perf_counter() - start) * 1000 / repeats

    landmark_features(raw[0])
    start = time.perf_counter()
    for i in range(repeats):
        hand_features = landmark_features(raw[i % len(raw)]).reshape(1, -1)
        model.predict(hand_features)
    combined_ms = (time.perf_counter() - start) * 1000 / repeats

    print(f"Predict time only: {predict_ms:.6f} ms/sample")
    print(f"landmark_features + predict time: {combined_ms:.6f} ms/sample")


if __name__ == "__main__":
    main()
