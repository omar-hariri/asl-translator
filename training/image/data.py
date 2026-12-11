"""Data loading with on-GPU augmentation for the Role 3 training pipeline.

preprocessing/augment.py (Role 2) defines the augmentation layers and the class
weights. Its load_datasets() applies the augmentation inside the tf.data
pipeline, i.e. on the CPU. Colab offers only 2 CPU cores, which limits training
to about 40 images/s while the GPU can process more than 1000 images/s.

Here the same augmentation (build_augmenter) runs on the GPU, in front of the
model, and is active only while training:
  * load_datasets()     same split as Role 2 (same seed, 85/15), no augmentation
  * with_augmentation() wraps a model; the exported model stays augmentation-free
"""
import keras
import tensorflow as tf

from preprocessing.augment import CLASSES, IMG_SIZE, build_augmenter
from training.image.config import INPUT_SHAPE, SEED, VAL_SPLIT


def load_datasets(folder, batch_size, val_split=VAL_SPLIT, seed=SEED):
    """Return (train_ds, val_ds, class_names); pixels are float32 in 0-255."""
    train_ds, val_ds = keras.utils.image_dataset_from_directory(
        folder,
        validation_split=val_split,
        subset="both",
        seed=seed,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        label_mode="int",
        class_names=CLASSES,
    )
    class_names = train_ds.class_names
    return train_ds.prefetch(tf.data.AUTOTUNE), val_ds.prefetch(tf.data.AUTOTUNE), class_names


def with_augmentation(model, seed=SEED):
    """Return a training wrapper: augmentation -> model (weights are shared).

    The augmentation layers act only when training=True, so evaluation and
    inference see the images unchanged. Save `model`, not the wrapper.
    """
    inputs = keras.Input(shape=INPUT_SHAPE, name="image")
    outputs = model(build_augmenter(seed)(inputs))
    return keras.Model(inputs, outputs, name=f"{model.name}_with_augmentation")
