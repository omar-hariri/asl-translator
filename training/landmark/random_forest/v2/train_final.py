"""Fit the selected E3 pipeline on every training row, with training-only augmentation."""
import json
import os
import time

import joblib
import numpy as np
import sklearn

from training.landmark.random_forest.train import train_model as train_v1_model
from training.landmark.random_forest.v2.config import (
    AUGMENTED_COPIES,
    FINAL_MODEL_PATH,
    FINAL_SPEED_REPORT,
    FINAL_TRAINING_SUMMARY,
    LANDMARK_NOISE_STD,
    N_ESTIMATORS,
    ROTATION_MAX_DEGREES,
    SEED,
    TRAIN_CSV,
)
from training.landmark.random_forest.v2.data import build_features, load_training_data
from training.landmark.random_forest.v2.predict import load_model, measure_model_time
from training.landmark.random_forest.v2.preprocessing import (
    ANGLE_FEATURE_VERSION,
    augment_training,
)


def main():
    overall_start = time.perf_counter()
    labels, _, raw = load_training_data(TRAIN_CSV)
    prep_start = time.perf_counter()
    augmented_raw = augment_training(raw, seed=SEED)
    augmented_labels = np.tile(labels, AUGMENTED_COPIES + 1)
    features = build_features(augmented_raw, ANGLE_FEATURE_VERSION)
    preparation_seconds = time.perf_counter() - prep_start

    fit_start = time.perf_counter()
    model = train_v1_model(features, augmented_labels, n_estimators=N_ESTIMATORS)
    fit_seconds = time.perf_counter() - fit_start

    bundle = {
        "model": model,
        "classes": list(model.classes_),
        "sklearn_version": sklearn.__version__,
        "feature_version": ANGLE_FEATURE_VERSION,
        "experiment": "E3_final_all_training_rows",
        "n_estimators": N_ESTIMATORS,
        "seed": SEED,
    }
    FINAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_start = time.perf_counter()
    joblib.dump(bundle, FINAL_MODEL_PATH, compress=3)
    save_seconds = time.perf_counter() - save_start
    model_size_mb = os.path.getsize(FINAL_MODEL_PATH) / (1024 * 1024)
    training_total_seconds = time.perf_counter() - overall_start

    speed_points = raw[:min(256, len(raw))]
    speed_features = build_features(speed_points, ANGLE_FEATURE_VERSION)
    inference_bundle = load_model(FINAL_MODEL_PATH)
    model_ms = measure_model_time(inference_bundle, speed_features)
    speed = {
        "model_ms_per_sample": model_ms,
        "n_jobs": inference_bundle["model"].n_jobs,
        "measurement": "median of 3 rounds x 300 single-sample predict_proba calls on features from the first 256 training rows",
        "timing_input_rows": len(speed_points),
    }
    FINAL_SPEED_REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(FINAL_SPEED_REPORT, "w", encoding="utf-8") as file:
        json.dump(speed, file, indent=2)

    summary = {
        "training_rows_before_augmentation": len(labels),
        "training_rows_after_augmentation": len(augmented_labels),
        "augmented_copies_per_row": AUGMENTED_COPIES,
        "rotation_max_degrees": ROTATION_MAX_DEGREES,
        "landmark_noise_std": LANDMARK_NOISE_STD,
        "feature_version": ANGLE_FEATURE_VERSION,
        "feature_count": int(features.shape[1]),
        "n_estimators": N_ESTIMATORS,
        "seed": SEED,
        "class_weight": "balanced",
        "preparation_seconds": preparation_seconds,
        "fit_seconds": fit_seconds,
        "save_seconds": save_seconds,
        "training_total_seconds": training_total_seconds,
        "model_size_mb": model_size_mb,
        "model_path": str(FINAL_MODEL_PATH),
        **speed,
    }
    FINAL_TRAINING_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    with open(FINAL_TRAINING_SUMMARY, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"Training rows: {len(labels)} -> {len(augmented_labels)} after augmentation")
    print(f"Preparation: {preparation_seconds:.1f}s; fit: {fit_seconds:.1f}s; save: {save_seconds:.1f}s")
    print(f"Total training pipeline: {training_total_seconds:.1f}s")
    print(f"Model size: {model_size_mb:.2f} MB")
    print(f"Model time: {model_ms:.3f} ms/sample (n_jobs={inference_bundle['model'].n_jobs})")
    print(f"Saved final model: {FINAL_MODEL_PATH}")
    print(f"Saved training summary: {FINAL_TRAINING_SUMMARY}")
    print(f"Saved speed report: {FINAL_SPEED_REPORT}")


if __name__ == "__main__":
    main()
