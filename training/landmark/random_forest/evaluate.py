import json
import os
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from training.landmark.random_forest.config import (
    CLASS_WEIGHT,
    CONFUSION_MATRIX,
    MODEL_PATH,
    SEED,
    SUMMARY_JSON,
    TRAIN_CSV,
    TEST_CSV,
    TEST_REPORT,
    VAL_SIZE,
)
from training.landmark.random_forest.data import build_features, load_csv, split_train_val
from training.landmark.random_forest.model import load_model


CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
EVAL_LOG = ROOT / "reports" / "landmark_rf_eval_log.txt"


class ReportLog:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()


def get_validation_scores(model):
    labels, filenames, raw = load_csv(TRAIN_CSV)
    features = build_features(raw)
    train_features, val_features, train_labels, val_labels = split_train_val(
        features, labels, seed=SEED, val_size=VAL_SIZE
    )
    predictions = model.predict(val_features)
    return (
        accuracy_score(val_labels, predictions),
        f1_score(val_labels, predictions, average="macro"),
    )


def save_test_report(labels, predictions):
    report = classification_report(
        labels,
        predictions,
        labels=CLASSES,
        output_dict=True,
        zero_division=0,
    )
    rows = []
    for letter in CLASSES:
        values = report[letter]
        rows.append({
            "Class": letter,
            "precision": values["precision"],
            "recall": values["recall"],
            "f1": values["f1-score"],
        })
    TEST_REPORT.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(TEST_REPORT, index=False)
    return frame


def save_confusion_matrix(labels, predictions):
    matrix = confusion_matrix(labels, predictions, labels=CLASSES)
    CONFUSION_MATRIX.parent.mkdir(parents=True, exist_ok=True)

    size = 16
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.set_xticks(np.arange(len(CLASSES)), labels=CLASSES)
    ax.set_yticks(np.arange(len(CLASSES)), labels=CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Landmark Random Forest Confusion Matrix")

    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if matrix[row, column] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(CONFUSION_MATRIX, dpi=150)
    plt.close(fig)
    return matrix


def print_lowest_f1(report):
    lowest = report.sort_values("f1").head(5)
    print("5 letters with lowest F1:")
    for _, row in lowest.iterrows():
        print(f"  {row['Class']}: {row['f1']:.6f}")


def print_common_confusions(matrix):
    confusions = []
    for true_index, true_label in enumerate(CLASSES):
        for predicted_index, predicted_label in enumerate(CLASSES):
            if true_index == predicted_index:
                continue
            count = int(matrix[true_index, predicted_index])
            if count:
                confusions.append((count, true_label, predicted_label))

    confusions.sort(key=lambda item: (-item[0], item[1], item[2]))
    print("5 most common confusions:")
    for count, true_label, predicted_label in confusions[:5]:
        print(f"  {true_label} predicted as {predicted_label}: {count}")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--test-csv", type=Path, default=TEST_CSV)
    args = parser.parse_args()

    frame = pd.read_csv(args.test_csv)
    row_count = len(frame)
    print(f"Test CSV rows: {row_count}")
    if row_count < 500:
        print("Stopping: test CSV has fewer than 500 rows; it does not appear to be the external test set.")
        return

    report_log = ReportLog(EVAL_LOG)
    sys.stdout = report_log
    try:
        print(f"Test CSV rows: {row_count}")

        bundle = load_model(MODEL_PATH)
        model = bundle["model"]
        model.n_jobs = 1

        test_labels, test_filenames, test_raw = load_csv(args.test_csv)
        test_features = build_features(test_raw)
        predictions = model.predict(test_features)

        test_accuracy = accuracy_score(test_labels, predictions)
        test_macro_f1 = f1_score(test_labels, predictions, average="macro")
        print(f"Test accuracy: {test_accuracy:.6f}")
        print(f"Test macro F1: {test_macro_f1:.6f}")

        test_report = save_test_report(test_labels, predictions)
        matrix = save_confusion_matrix(test_labels, predictions)
        print_lowest_f1(test_report)
        print_common_confusions(matrix)

        validation_accuracy, validation_macro_f1 = get_validation_scores(model)
        print(f"Validation accuracy: {validation_accuracy:.6f}")
        print(f"Validation macro F1: {validation_macro_f1:.6f}")

        model_path = MODEL_PATH
        size_mb = os.path.getsize(model_path) / (1024 * 1024)
        summary = {
            "validation_accuracy": validation_accuracy,
            "validation_macro_f1": validation_macro_f1,
            "test_accuracy": test_accuracy,
            "test_macro_f1": test_macro_f1,
            "ms_per_sample": None,
            "model_size_mb": size_mb,
            "number_of_trees": len(model.estimators_),
            "seed": SEED,
            "split_size": VAL_SIZE,
            "class_weight": CLASS_WEIGHT,
            "date": datetime.now().isoformat(timespec="seconds"),
        }
        SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
        with open(SUMMARY_JSON, "w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2)

        print(f"Saved test report: {TEST_REPORT}")
        print(f"Saved confusion matrix: {CONFUSION_MATRIX}")
        print(f"Saved summary: {SUMMARY_JSON}")
        print(f"Saved printed report: {EVAL_LOG}")
    finally:
        sys.stdout = report_log.stdout
        report_log.close()


if __name__ == "__main__":
    main()
