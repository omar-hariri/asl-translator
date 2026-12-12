import joblib
import numpy as np
import sklearn
import time

from training.landmark.random_forest.v2.config import (
    FINAL_MODEL_PATH,
    SPEED_REPEATS,
    SPEED_ROUNDS,
)
from training.landmark.random_forest.v2.preprocessing import (
    BASE_FEATURE_VERSION,
    features_for_hand,
)


def load_model(path=FINAL_MODEL_PATH):
    bundle = joblib.load(path)
    saved_version = bundle.get("sklearn_version")
    if saved_version != sklearn.__version__:
        print(
            f"Warning: saved model used scikit-learn {saved_version}, "
            f"but installed version is {sklearn.__version__}."
        )
    bundle["model"].n_jobs = 1
    return bundle


def predict(model_bundle, points):
    feature_version = model_bundle.get("feature_version", BASE_FEATURE_VERSION)
    features = features_for_hand(points, feature_version).reshape(1, -1)
    probabilities = model_bundle["model"].predict_proba(features)[0]
    best_index = int(np.argmax(probabilities))
    letter = str(model_bundle["model"].classes_[best_index])
    return letter, float(probabilities[best_index])


def measure_prediction_time(
    model_bundle, points, repeats=SPEED_REPEATS, rounds=SPEED_ROUNDS
):
    """Measure normalization, forest prediction, and their combined latency."""
    model = model_bundle["model"]
    model.n_jobs = 1
    points = np.asarray(points, dtype=np.float32).reshape(-1, 21, 3)
    feature_version = model_bundle.get("feature_version", BASE_FEATURE_VERSION)
    features = np.asarray(
        [features_for_hand(hand, feature_version) for hand in points], dtype=np.float32
    )

    def time_loop(operation):
        operation(0)
        start = time.perf_counter()
        for index in range(repeats):
            operation(index % len(points))
        return (time.perf_counter() - start) * 1000 / repeats

    def full_prediction(index):
        return predict(model_bundle, points[index])

    timings = {"preprocessing": [], "model": [], "combined": []}
    operations = {
        "preprocessing": lambda index: features_for_hand(points[index], feature_version),
        "model": lambda index: model.predict(features[index:index + 1]),
        "combined": full_prediction,
    }

    order = ("preprocessing", "model", "combined")
    for round_index in range(rounds):
        round_order = order if round_index % 2 == 0 else tuple(reversed(order))
        for name in round_order:
            timings[name].append(time_loop(operations[name]))

    return {
        "preprocessing_ms_per_sample": float(np.median(timings["preprocessing"])),
        "model_ms_per_sample": float(np.median(timings["model"])),
        "combined_ms_per_sample": float(np.median(timings["combined"])),
        "rounds": rounds,
        "repeats_per_round": repeats,
        "n_jobs": model.n_jobs,
    }


def measure_model_time(model_bundle, features, repeats=SPEED_REPEATS, rounds=SPEED_ROUNDS):
    """Measure only single-sample forest inference; n_jobs is set here for inference."""
    model = model_bundle["model"]
    model.n_jobs = 1
    features = np.asarray(features, dtype=np.float32)
    round_times = []
    sample_count = min(len(features), 256)
    features = features[:sample_count]
    for _ in range(rounds):
        model.predict_proba(features[:1])
        start = time.perf_counter()
        for index in range(repeats):
            model.predict_proba(features[index % sample_count:index % sample_count + 1])
        round_times.append((time.perf_counter() - start) * 1000 / repeats)
    return float(np.median(round_times))


