from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]

SEED = 42
VAL_SIZE = 0.15
N_ESTIMATORS = 300
CLASS_WEIGHT = "balanced"

TRAIN_CSV = ROOT / "data" / "processed" / "landmarks_train.csv"
TEST_CSV = ROOT / "data" / "processed" / "landmarks_test.csv"
MODEL_PATH = ROOT / "models" / "landmark" / "random_forest" / "landmark_rf.joblib"

RF_REPORT_DIR = ROOT / "reports" / "landmark" / "random_forest"
VALIDATION_REPORT = RF_REPORT_DIR / "validation.csv"
TEST_REPORT = RF_REPORT_DIR / "test_report.csv"
CONFUSION_MATRIX = RF_REPORT_DIR / "confusion_matrix.png"
SUMMARY_JSON = RF_REPORT_DIR / "summary.json"
