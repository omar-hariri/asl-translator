"""Export a trained run as the files the application expects.

    models/image/mobilenet_v2/model.keras      final model (normalisation included)
    models/image/mobilenet_v2/labels.json      JSON list of the 26 letters; index i = output unit i
    models/image/mobilenet_v2/model_info.json  provenance: run, metrics, checksum, library versions

Usage (from the repository root):
    python -m training.image.export --run mobilenetv2
"""
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from preprocessing.augment import CLASSES
from training.image.config import INPUT_SHAPE, MODELS_DIR, NUM_CLASSES, RUNS_DIR
from training.image.train import measure_latency


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model(path):
    """Reload the saved file and check the contract the app relies on."""
    model = keras.models.load_model(path)  # fails if custom layers are inside
    if tuple(model.input_shape) != (None, *INPUT_SHAPE):
        raise ValueError(f"Unexpected input shape: {model.input_shape}")
    if tuple(model.output_shape) != (None, NUM_CLASSES):
        raise ValueError(f"Unexpected output shape: {model.output_shape}")
    frames = np.random.randint(0, 256, size=(2, *INPUT_SHAPE)).astype("float32")
    probabilities = model(frames, training=False).numpy()
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("The model output is not a probability distribution.")
    return measure_latency(model)


def export_run(run_name, runs_dir=RUNS_DIR, models_dir=MODELS_DIR):
    run_dir = Path(runs_dir) / run_name
    source = run_dir / "best.keras"
    if not source.is_file():
        raise FileNotFoundError(f"No trained model at {source}")

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / "model.keras"
    shutil.copy2(source, target)
    latency = verify_model(target)

    (models_dir / "labels.json").write_text(json.dumps(list(CLASSES)) + "\n", encoding="utf-8")

    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    info = {
        "run": run_name,
        "architecture": summary.get("architecture"),
        "validation": summary.get("validation"),  # null if the run was recovered from a checkpoint
        "sha256": sha256_of(target),
        "input": {
            "shape": list(INPUT_SHAPE),
            "dtype": "float32",
            "color_order": "RGB",
            "value_range": "0-255 (normalisation is inside the model)",
        },
        "output": "softmax probabilities, order = labels.json",
        "latency_check": {**latency, "note": "model only, measured on the exporting machine"},
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "exported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (models_dir / "model_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {run_name} -> {target} (model-only latency {latency['latency_ms']} ms)")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export a trained run to models/.")
    parser.add_argument("--run", required=True, help="Run name inside the runs directory.")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args(argv)
    export_run(args.run, args.runs_dir, args.models_dir)


if __name__ == "__main__":
    main()
