
import tensorflow as tf

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    Input,
    GlobalAveragePooling2D,
    Dense,
    Dropout,
    Rescaling
)
from tensorflow.keras.models import Model


def build_mobilenetv2_model():

    # Input layer
    inputs = Input(shape=(224, 224, 3))

    # Our data is already normalized to 0-1.
    # MobileNetV2 expects values in -1 to +1.
    x = Rescaling(scale=2.0, offset=-1.0)(inputs)

    # Load pretrained MobileNetV2
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    # Freeze pretrained layers
    base_model.trainable = False

    # Extract image features
    x = base_model(x, training=False)

    # Classification layers
    x = GlobalAveragePooling2D()(x)

    x = Dense(128, activation="relu")(x)

    x = Dropout(0.5)(x)

    outputs = Dense(4, activation="softmax")(x)

    # Create final model
    model = Model(inputs=inputs, outputs=outputs)

    return model


def compile_mobilenetv2_model(model):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
