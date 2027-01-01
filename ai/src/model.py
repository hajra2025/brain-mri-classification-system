
import tensorflow as tf
from tensorflow.keras import layers, models


def build_cnn_model():

    model = models.Sequential([

        layers.Input(shape=(224, 224, 3)),

        # First Convolution Block
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Second Convolution Block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Third Convolution Block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Fourth Convolution Block
        layers.Conv2D(256, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Flatten
        layers.Flatten(),

        # Dense Layer
        layers.Dense(128, activation='relu'),

        # Dropout
        layers.Dropout(0.5),

        # Output Layer
        layers.Dense(4, activation='softmax')
    ])

    return model


def compile_cnn_model(model):

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss='categorical_crossentropy',

        metrics=['accuracy']
    )

    return model


if __name__ == "__main__":

    model = build_cnn_model()

    model = compile_cnn_model(model)

    print("\nCNN Model Architecture:\n")

    model.summary()

    print("\nModel Compilation Successful!")

    print("Optimizer: Adam")
    print("Learning Rate: 0.001")
    print("Loss Function: Categorical Crossentropy")
    print("Metric: Accuracy")
