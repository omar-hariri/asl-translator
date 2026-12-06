from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

SEED = 42
VAL_SIZE = 0.15
N_ESTIMATORS = 300
CLASS_WEIGHT = "balanced"

TRAIN_CSV = ROOT / "data" / "processed" / "landmarks_train.csv"
TEST_CSV = ROOT / "data" / "processed" / "landmarks_test.csv"
MODEL_PATH = ROOT / "models" / "landmark_rf.joblib"

VALIDATION_REPORT = ROOT / "reports" / "landmark_rf_validation.csv"
TEST_REPORT = ROOT / "reports" / "landmark_rf_test_report.csv"
CONFUSION_MATRIX = ROOT / "reports" / "figures" / "landmark_rf_confusion_matrix.png"
SUMMARY_JSON = ROOT / "reports" / "landmark_rf_summary.json"
