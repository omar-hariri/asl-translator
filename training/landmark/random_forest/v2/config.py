from pathlib import Path

from training.landmark.random_forest.config import (
    SEED as V1_SEED,
    TEST_CSV as V1_TEST_CSV,
    TRAIN_CSV as V1_TRAIN_CSV,
)


ROOT = Path(__file__).resolve().parents[4]
SEED = V1_SEED
N_ESTIMATORS = 100
SPEED_REPEATS = 300
SPEED_ROUNDS = 3
ROTATION_MAX_DEGREES = 15.0
LANDMARK_NOISE_STD = 0.003
AUGMENTED_COPIES = 2
TRAIN_CSV = V1_TRAIN_CSV
TEST_CSV = V1_TEST_CSV
FINAL_MODEL_PATH = ROOT / "models" / "landmark" / "random_forest" / "landmark_rf_v2_final.joblib"
V2_REPORT_DIR = ROOT / "reports" / "landmark" / "random_forest" / "v2"
FINAL_TRAINING_SUMMARY = V2_REPORT_DIR / "v2_final_training_summary.json"
FINAL_SPEED_REPORT = V2_REPORT_DIR / "v2_final_speed.json"
TEST_REPORT = V2_REPORT_DIR / "v2_test_report.csv"
CONFUSION_MATRIX = V2_REPORT_DIR / "v2_confusion_matrix.png"
TEST_SUMMARY = V2_REPORT_DIR / "v2_test_summary.json"
COORDINATE_COLUMNS = [f"{axis}{i}" for i in range(21) for axis in "xyz"]
