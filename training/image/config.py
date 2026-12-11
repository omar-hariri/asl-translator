"""Shared settings for the Role 3 training pipeline.

The class list and image size come from preprocessing/augment.py (Role 2), so
the training code can never disagree with the data pipeline.

Paths can be redirected with environment variables (used on Colab to keep
results on Google Drive):
    ASL_DATA_DIR     folder with one sub-folder per letter (default: data/cropped/train)
    ASL_RUNS_DIR     where experiment runs are stored      (default: training/image/runs)
    ASL_REPORTS_DIR  where tables and plots are written    (default: training/image/reports)
"""
import os
from dataclasses import dataclass
from pathlib import Path

from preprocessing.augment import CLASSES, IMG_SIZE

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("ASL_DATA_DIR", ROOT / "data" / "cropped" / "train"))
RUNS_DIR = Path(os.environ.get("ASL_RUNS_DIR", ROOT / "training" / "image" / "runs"))
REPORTS_DIR = Path(os.environ.get("ASL_REPORTS_DIR", ROOT / "training" / "image" / "reports"))
MODELS_DIR = ROOT / "models" / "image" / "mobilenet_v2"

NUM_CLASSES = len(CLASSES)
INPUT_SHAPE = (IMG_SIZE, IMG_SIZE, 3)  # RGB, pixel values 0-255
SEED = 42
VAL_SPLIT = 0.15  # 85% train / 15% validation

BASELINE = "baseline_cnn"
MOBILENET = "mobilenetv2"


@dataclass(frozen=True)
class TrainConfig:
    """Hyper-parameters of one experiment."""

    name: str
    architecture: str
    batch_size: int = 32
    dropout: float = 0.3
    pretrained: bool = True  # ImageNet weights for MobileNetV2
    seed: int = SEED
    patience: int = 4  # early-stopping patience on val_loss

    # Baseline CNN
    epochs: int = 30
    learning_rate: float = 1e-3

    # MobileNetV2: phase 1 trains the new head, phase 2 fine-tunes the top layers
    head_epochs: int = 6
    head_learning_rate: float = 1e-3
    fine_tune_epochs: int = 14
    fine_tune_layers: int = 40
    fine_tune_learning_rate: float = 1e-5


PRESETS = {
    BASELINE: TrainConfig(name=BASELINE, architecture=BASELINE),
    MOBILENET: TrainConfig(name=MOBILENET, architecture=MOBILENET),
}
