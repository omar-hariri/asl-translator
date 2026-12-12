"""One-time final external evaluation; speed is measured separately on validation data."""
import json
from datetime import datetime
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from training.landmark.random_forest.v2.config import (
    CONFUSION_MATRIX,
    FINAL_MODEL_PATH,
    FINAL_SPEED_REPORT,
    FINAL_TRAINING_SUMMARY,
    TEST_CSV,
    TEST_REPORT,
    TEST_SUMMARY,
)
from training.landmark.random_forest.v2.data import load_training_data
from training.landmark.random_forest.v2.preprocessing import features_for_batch
from training.landmark.random_forest.v2.predict import load_model


def evaluate_external_once(test_csv=TEST_CSV):
    if TEST_SUMMARY.exists() or TEST_REPORT.exists() or CONFUSION_MATRIX.exists():
        raise FileExistsError("A v2 external evaluation output already exists; refusing to rerun.")
    bundle = load_model(FINAL_MODEL_PATH)
    labels, _, raw = load_training_data(test_csv)
    if len(labels) != 778:
        raise ValueError(f"Expected the 778-row external test set, found {len(labels)} rows.")
    features = features_for_batch(raw, bundle.get("feature_version", "v1_landmark_features"))
    # One batch prediction call on the external test set.
    predictions = bundle["model"].predict(features)

    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average="macro")
    classes = list(bundle["model"].classes_)
    report = classification_report(
        labels, predictions, labels=classes, output_dict=True, zero_division=0
    )
    rows = [
        {
            "Class": label,
            "precision": report[label]["precision"],
            "recall": report[label]["recall"],
            "f1": report[label]["f1-score"],
        }
        for label in classes
    ]
    TEST_REPORT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TEST_REPORT, index=False)

    matrix = confusion_matrix(labels, predictions, labels=classes)
    fig, ax = plt.subplots(figsize=(16, 16))
    ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.set_xticks(np.arange(len(classes)), labels=classes)
    ax.set_yticks(np.arange(len(classes)), labels=classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Landmark Random Forest v2 Confusion Matrix")
    for row_index in range(len(classes)):
        for column_index in range(len(classes)):
            if matrix[row_index, column_index]:
                ax.text(column_index, row_index, str(matrix[row_index, column_index]),
                        ha="center", va="center", fontsize=7)
    fig.tight_layout()
    CONFUSION_MATRIX.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CONFUSION_MATRIX, dpi=150)
    plt.close(fig)

    with open(FINAL_TRAINING_SUMMARY, encoding="utf-8") as file:
        training_summary = json.load(file)
    with open(FINAL_SPEED_REPORT, encoding="utf-8") as file:
        speed = json.load(file)
    confusions = []
    for true_index, true_letter in enumerate(classes):
        for predicted_index, predicted_letter in enumerate(classes):
            if true_index == predicted_index:
                continue
            count = int(matrix[true_index, predicted_index])
            if count:
                confusions.append({
                    "true": true_letter,
                    "predicted": predicted_letter,
                    "count": count,
                })
    confusions.sort(key=lambda item: (-item["count"], item["true"], item["predicted"]))
    weakest = sorted(rows, key=lambda item: item["f1"])[:5]
    summary = {
        "external_rows": len(labels),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "per_letter_f1": {row["Class"]: float(row["f1"]) for row in rows},
        "weakest_five_letters": [
            {"letter": row["Class"], "f1": float(row["f1"])} for row in weakest
        ],
        "largest_five_confusions": confusions[:5],
        "model_size_mb": os.path.getsize(FINAL_MODEL_PATH) / (1024 * 1024),
        "model_ms_per_sample": speed["model_ms_per_sample"],
        "inference_n_jobs": speed["n_jobs"],
        "feature_version": bundle.get("feature_version"),
        "n_estimators": training_summary["n_estimators"],
        "training_summary": str(FINAL_TRAINING_SUMMARY),
        "date": datetime.now().isoformat(timespec="seconds"),
    }
    with open(TEST_SUMMARY, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"External accuracy: {accuracy:.6f}")
    print(f"External macro F1: {macro_f1:.6f}")
    print("Weakest letters:")
    for row in weakest:
        print(f"  {row['Class']}: F1={row['f1']:.6f}")
    print("Largest confusions:")
    for item in confusions[:5]:
        print(f"  {item['true']} predicted as {item['predicted']}: {item['count']}")
    print(f"Model size: {summary['model_size_mb']:.2f} MB")
    print(f"Model time: {summary['model_ms_per_sample']:.3f} ms/sample")
    print(f"Saved per-letter report: {TEST_REPORT}")
    print(f"Saved confusion matrix: {CONFUSION_MATRIX}")
    print(f"Saved summary: {TEST_SUMMARY}")


if __name__ == "__main__":
    evaluate_external_once()
