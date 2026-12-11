"""Model definitions: baseline CNN and MobileNetV2 transfer learning.

Both models share one input/output contract:
    input : float32 (batch, 224, 224, 3), RGB, pixel values 0-255
    output: float32 (batch, 26), softmax probabilities in the order of CLASSES

The normalisation is part of the model, so the app never has to normalise and
the training/serving mismatch cannot happen.
"""
import keras
from keras import layers

from training.image.config import BASELINE, INPUT_SHAPE, MOBILENET, NUM_CLASSES, TrainConfig


def build_baseline_cnn(dropout=0.3):
    """Four blocks of 2 x (Conv-BatchNorm-ReLU) + max-pool, then a global-pool classifier."""
    inputs = keras.Input(shape=INPUT_SHAPE, name="image")
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)
    for block, filters in enumerate((32, 64, 128, 256), start=1):
        for conv in (1, 2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"block{block}_conv{conv}")(x)
            x = layers.BatchNormalization(name=f"block{block}_bn{conv}")(x)
            x = layers.Activation("relu", name=f"block{block}_relu{conv}")(x)
        x = layers.MaxPooling2D(name=f"block{block}_pool")(x)
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.Dropout(dropout, name="dropout_1")(x)
    x = layers.Dense(128, activation="relu", name="dense")(x)
    x = layers.Dropout(dropout, name="dropout_2")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="probabilities")(x)
    return keras.Model(inputs, outputs, name=BASELINE)


def build_mobilenetv2(dropout=0.3, pretrained=True):
    """Frozen MobileNetV2 backbone + global pooling + dropout + softmax head."""
    backbone = keras.applications.MobileNetV2(
        input_shape=INPUT_SHAPE,
        include_top=False,
        weights="imagenet" if pretrained else None,
        name="mobilenetv2_backbone",
    )
    backbone.trainable = False

    inputs = keras.Input(shape=INPUT_SHAPE, name="image")
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_preprocess")(inputs)  # 0-255 -> [-1, 1]
    x = backbone(x, training=False)  # BatchNorm stays in inference mode, also during fine-tuning
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="probabilities")(x)
    return keras.Model(inputs, outputs, name=MOBILENET)


def build_model(cfg: TrainConfig):
    if cfg.architecture == BASELINE:
        return build_baseline_cnn(cfg.dropout)
    if cfg.architecture == MOBILENET:
        return build_mobilenetv2(cfg.dropout, cfg.pretrained)
    raise ValueError(f"Unknown architecture: {cfg.architecture}")


def get_backbone(model):
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    raise ValueError("This model has no nested backbone (MobileNetV2 only).")


def unfreeze_top_layers(model, num_layers):
    """Make the last `num_layers` backbone layers trainable; BatchNorm stays frozen."""
    backbone = get_backbone(model)
    backbone.trainable = True
    for layer in backbone.layers[:-num_layers]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def compile_model(model, learning_rate):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top3_accuracy"),
        ],
    )
