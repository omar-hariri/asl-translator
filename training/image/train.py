"""Train one experiment: baseline CNN or MobileNetV2 transfer learning.

Usage (from the repository root):
    python -m training.image.train --preset baseline_cnn
        python -m training.image.train --preset mobilenetv2
        python -m training.image.train --preset all

The 85/15 split, the augmentation layers and the class weights come from
preprocessing/augment.py (Role 2); training/data.py runs the augmentation on
the GPU. Each run is stored in <runs-dir>/<name>/:
    best.keras     model (no augmentation) with the weights of the lowest val_loss
    history.json   per-epoch metrics (train and validation)
    summary.json   final validation metrics, size, speed and configuration
"""
import argparse
import dataclasses
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from preprocessing.augment import CLASSES, class_weights
from training.image.config import (
    BASELINE,
    DATA_DIR,
    INPUT_SHAPE,
    MOBILENET,
    PRESETS,
    RUNS_DIR,
    VAL_SPLIT,
    TrainConfig,
)
from training.image.data import load_datasets, with_augmentation
from training.image.models import build_model, compile_model, unfreeze_top_layers

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

# Reloading the phase-1 checkpoint into the fine-tuning model: the saved optimizer state
# does not match the new optimizer. Only the model weights are needed, so this is harmless.
warnings.filterwarnings("ignore", message="Skipping variable loading for optimizer")


def count_images(data_dir):
    return sum(1 for f in Path(data_dir).rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES)


def measure_latency(model, runs=50, warmup=5):
    """Average time of one frame through the compiled model alone (no camera, no MediaPipe).

    The model is compiled with tf.function, the way an application should call it;
    an eager call is several times slower because of Python overhead.
    """

    @tf.function
    def infer(frame):
        return model(frame, training=False)

    frame = tf.constant(np.random.randint(0, 256, size=(1, *INPUT_SHAPE)).astype("float32"))
    for _ in range(warmup):
        infer(frame).numpy()
    start = time.perf_counter()
    for _ in range(runs):
        infer(frame).numpy()
    latency_ms = (time.perf_counter() - start) / runs * 1000.0
    return {"latency_ms": round(latency_ms, 2), "fps_model_only": round(1000.0 / latency_ms, 1)}


def fit_phase(model, cfg, train_ds, val_ds, weights, epochs, initial_epoch, checkpoint, best_loss=None):
    """Train for one phase, then reload the best weights seen so far."""
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            checkpoint,
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            save_weights_only=True,
            initial_value_threshold=best_loss,
        ),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg.patience),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=max(1, cfg.patience // 2), min_lr=1e-7
        ),
    ]
    result = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        initial_epoch=initial_epoch,
        class_weight=weights,
        callbacks=callbacks,
        shuffle=False,  # the dataset is already shuffled by Keras
        verbose=2,
    )
    if Path(checkpoint).exists():
        model.load_weights(checkpoint)
    return {key: [float(v) for v in values] for key, values in result.history.items()}


def run_experiment(cfg: TrainConfig, data_dir=DATA_DIR, runs_dir=RUNS_DIR):
    """Train `cfg`, store the run and return its summary."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(cfg.seed)

    run_dir = Path(runs_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "best.weights.h5"
    checkpoint.unlink(missing_ok=True)

    train_ds, val_ds, class_names = load_datasets(data_dir, cfg.batch_size, VAL_SPLIT, cfg.seed)
    if list(class_names) != CLASSES:
        raise ValueError(f"Unexpected class order: {class_names}")
    weights = class_weights(data_dir)
    total_images = count_images(data_dir)
    val_images = int(VAL_SPLIT * total_images)  # same rule Keras uses for the split

    model = build_model(cfg)
    trainer = with_augmentation(model, cfg.seed)  # shares weights with `model`
    history = {}
    phase_boundary = None
    started = time.perf_counter()

    if cfg.architecture == BASELINE:
        compile_model(trainer, cfg.learning_rate)
        new = fit_phase(trainer, cfg, train_ds, val_ds, weights, cfg.epochs, 0, checkpoint)
        for key, values in new.items():
            history.setdefault(key, []).extend(values)
    elif cfg.architecture == MOBILENET:
        # Phase 1: train only the new classification head.
        compile_model(trainer, cfg.head_learning_rate)
        new = fit_phase(trainer, cfg, train_ds, val_ds, weights, cfg.head_epochs, 0, checkpoint)
        for key, values in new.items():
            history.setdefault(key, []).extend(values)
        phase_boundary = len(history["loss"])

        # Phase 2: fine-tune the top backbone layers with a much lower learning rate.
        unfreeze_top_layers(model, cfg.fine_tune_layers)
        compile_model(trainer, cfg.fine_tune_learning_rate)
        new = fit_phase(
            trainer, cfg, train_ds, val_ds, weights,
            phase_boundary + cfg.fine_tune_epochs, phase_boundary, checkpoint,
            best_loss=min(history["val_loss"]),
        )
        for key, values in new.items():
            history.setdefault(key, []).extend(values)
    else:
        raise ValueError(f"Unknown architecture: {cfg.architecture}")

    training_seconds = time.perf_counter() - started
    metrics = trainer.evaluate(val_ds, return_dict=True, verbose=0)
    model_path = run_dir / "best.keras"
    model.save(model_path)

    summary = {
        "name": cfg.name,
        "architecture": cfg.architecture,
        "config": dataclasses.asdict(cfg),
        "train_images": total_images - val_images,
        "validation_images": val_images,
        "epochs_run": len(history["loss"]),
        "phase_boundary": phase_boundary,
        "validation": {
            "loss": round(float(metrics["loss"]), 5),
            "accuracy": round(float(metrics["accuracy"]), 5),
            "top3_accuracy": round(float(metrics["top3_accuracy"]), 5),
        },
        "parameters_total": int(model.count_params()),
        "model_size_mb": round(model_path.stat().st_size / 1e6, 2),
        "training_minutes": round(training_seconds / 60.0, 1),
        "device": "GPU" if tf.config.list_physical_devices("GPU") else "CPU",
        **measure_latency(model),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (run_dir / "history.json").write_text(
        json.dumps({"phase_boundary": phase_boundary, "metrics": history}, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    checkpoint.unlink(missing_ok=True)
    print(f"[{cfg.name}] val_accuracy={summary['validation']['accuracy']:.4f}  saved in {run_dir}")
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train the ASL letter classifier.")
    parser.add_argument("--preset", choices=[*PRESETS, "all"], default="all")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--name", help="Run name (single preset only). Default: the preset name.")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int, help="Baseline CNN epochs.")
    parser.add_argument("--head-epochs", type=int, help="MobileNetV2 phase-1 epochs.")
    parser.add_argument("--fine-tune-epochs", type=int, help="MobileNetV2 phase-2 epochs.")
    parser.add_argument("--no-pretrained", action="store_true", help="Random init (offline tests only).")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    names = list(PRESETS) if args.preset == "all" else [args.preset]
    if args.name and len(names) > 1:
        raise SystemExit("--name can only be used with a single preset.")

    overrides = {
        key: value
        for key, value in {
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "head_epochs": args.head_epochs,
            "fine_tune_epochs": args.fine_tune_epochs,
        }.items()
        if value is not None
    }
    if args.no_pretrained:
        overrides["pretrained"] = False

    for preset in names:
        cfg = dataclasses.replace(PRESETS[preset], **overrides)
        if args.name:
            cfg = dataclasses.replace(cfg, name=args.name)
        run_experiment(cfg, data_dir=args.data_dir, runs_dir=args.runs_dir)


if __name__ == "__main__":
    main()
