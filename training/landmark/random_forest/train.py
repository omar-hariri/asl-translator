import argparse
import os
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from training.landmark.random_forest.config import (
    CLASS_WEIGHT,
    MODEL_PATH,
    N_ESTIMATORS,
    SEED,
    TRAIN_CSV,
    VALIDATION_REPORT,
)
from training.landmark.random_forest.data import build_features, check_features, load_csv, split_train_val


def train_model(features, labels, n_estimators, min_samples_leaf=1):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        n_jobs=-1,
        random_state=SEED,
        class_weight=CLASS_WEIGHT,
        min_samples_leaf=min_samples_leaf,
    )
    model.fit(features, labels)
    return model


def measure_prediction_speed(model, features, repeats=1000):
    model.n_jobs = 1
    sample = features[[0]]
    model.predict(sample)
    start = time.perf_counter()
    for _ in range(repeats):
        model.predict(sample)
    elapsed = time.perf_counter() - start
    return elapsed * 1000 / repeats


def evaluate(model, features, labels):
    predictions = model.predict(features)
    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average="macro")
    report = classification_report(
        labels,
        predictions,
        labels=list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
        output_dict=True,
        zero_division=0,
    )
    rows = []
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        values = report[letter]
        rows.append({
            "Class": letter,
            "precision": values["precision"],
            "recall": values["recall"],
            "f1": values["f1-score"],
        })
    return accuracy, macro_f1, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", type=Path, default=TRAIN_CSV)
    parser.add_argument("--out", type=Path, default=MODEL_PATH)
    parser.add_argument("--n-estimators", type=int, default=N_ESTIMATORS)
    args = parser.parse_args()

    labels, filenames, raw = load_csv(args.train_csv)
    features = build_features(raw)
    check_features(features, raw[0], labels)

    train_features, val_features, train_labels, val_labels = split_train_val(features, labels)
    model = train_model(train_features, train_labels, args.n_estimators)
    accuracy, macro_f1, report_rows = evaluate(model, val_features, val_labels)

    VALIDATION_REPORT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report_rows).to_csv(VALIDATION_REPORT, index=False)
    print(f"Validation accuracy: {accuracy:.6f}")
    print(f"Validation macro F1: {macro_f1:.6f}")

    ms_per_sample = measure_prediction_speed(model, val_features)
    print(f"Average prediction time: {ms_per_sample:.6f} ms/sample")

    bundle = {
        "model": model,
        "classes": list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
        "sklearn_version": sklearn.__version__,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.out, compress=3)

    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"Model size: {size_mb:.2f} MB")

    if size_mb > 100:
        print("Model is larger than 100 MB. Training fallback with min_samples_leaf=2.")
        fallback = train_model(train_features, train_labels, args.n_estimators, min_samples_leaf=2)
        fallback_accuracy, fallback_macro_f1, fallback_rows = evaluate(fallback, val_features, val_labels)
        fallback_bundle = {
            "model": fallback,
            "classes": list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
            "sklearn_version": sklearn.__version__,
        }
        joblib.dump(fallback_bundle, args.out, compress=3)
        fallback_size_mb = os.path.getsize(args.out) / (1024 * 1024)
        print(f"Fallback validation accuracy: {fallback_accuracy:.6f}")
        print(f"Fallback validation macro F1: {fallback_macro_f1:.6f}")
        print(f"Fallback model size: {fallback_size_mb:.2f} MB")
        print("Both model sizes and validation scores require Omar's decision before choosing settings.")
        print(f"Original validation accuracy: {accuracy:.6f}; original macro F1: {macro_f1:.6f}")


if __name__ == "__main__":
    main()
