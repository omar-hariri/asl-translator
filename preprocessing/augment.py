from pathlib import Path

import keras
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
CROPPED_TRAIN = ROOT / "data" / "cropped" / "train"
IMG_SIZE = 224


class RandomGaussianBlur(keras.layers.Layer):
    def __init__(self, max_sigma=1.5, rate=0.3, kernel_size=5, seed=None, **kwargs):
        super().__init__(**kwargs)
        self.max_sigma = max_sigma
        self.rate = rate
        self.kernel_size = kernel_size
        self.seed = seed

    def blur(self, images, sigma):
        r = self.kernel_size // 2
        x = tf.range(-r, r + 1, dtype=tf.float32)
        k = tf.exp(-(x ** 2) / (2 * sigma ** 2))
        k = k / tf.reduce_sum(k)
        kernel = tf.tensordot(k, k, axes=0)
        kernel = tf.tile(kernel[:, :, None, None], [1, 1, 3, 1])
        padded = tf.pad(images, [[0, 0], [r, r], [r, r], [0, 0]], mode="REFLECT")
        return tf.nn.depthwise_conv2d(padded, kernel, [1, 1, 1, 1], "VALID")

    def call(self, images, training=None):
        if not training:
            return images
        images = tf.cast(images, tf.float32)
        sigma = tf.random.uniform([], 0.3, self.max_sigma, seed=self.seed)
        blurred = self.blur(images, sigma)
        batch = tf.shape(images)[0]
        pick = tf.random.uniform([batch, 1, 1, 1], seed=self.seed) < self.rate
        return tf.where(pick, blurred, images)

    def get_config(self):
        config = super().get_config()
        config.update(max_sigma=self.max_sigma, rate=self.rate, kernel_size=self.kernel_size, seed=self.seed)
        return config


class Clip(keras.layers.Layer):
    def call(self, images):
        return tf.clip_by_value(images, 0.0, 255.0)


def build_augmenter(seed=None):
    return keras.Sequential([
        keras.layers.RandomBrightness(0.2, value_range=(0, 255), seed=seed),
        keras.layers.RandomRotation(15 / 360, fill_mode="reflect", seed=seed),
        keras.layers.RandomZoom((-0.15, 0.15), fill_mode="reflect", seed=seed),
        RandomGaussianBlur(seed=seed),
        Clip(),
    ], name="augmentation")


def load_datasets(folder=CROPPED_TRAIN, val_split=0.15, batch_size=32, seed=42, label_mode="int"):
    train_ds, val_ds = keras.utils.image_dataset_from_directory(
        folder,
        validation_split=val_split,
        subset="both",
        seed=seed,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        label_mode=label_mode,
        class_names=CLASSES,
    )
    class_names = train_ds.class_names
    augmenter = build_augmenter(seed)
    train_ds = train_ds.map(lambda x, y: (augmenter(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return train_ds.prefetch(tf.data.AUTOTUNE), val_ds.prefetch(tf.data.AUTOTUNE), class_names


def class_weights(folder=CROPPED_TRAIN):
    counts = [sum(1 for f in (Path(folder) / n).iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")) for n in CLASSES]
    total = sum(counts)
    return {i: total / (len(counts) * c) for i, c in enumerate(counts)}
