
import tensorflow as tf
from pathlib import Path


# Image preprocessing configuration
IMAGE_SIZE = (224, 224)


def preprocess_image(image_path):
    """
    Load and preprocess a single brain MRI image.
    """

    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMAGE_SIZE,
        color_mode="rgb"
    )

    image = tf.keras.utils.img_to_array(image)

    # Normalize pixel values between 0 and 1
    image = image / 255.0

    # Add batch dimension
    image = tf.expand_dims(image, axis=0)

    return image


def preprocess_dataset(dataset):
    """
    Normalize image batches between 0 and 1.
    Use this only for datasets that have not already been normalized.
    """

    normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)

    return dataset.map(
        lambda images, labels: (
            normalization_layer(images),
            labels
        ),
        num_parallel_calls=tf.data.AUTOTUNE
    )


if __name__ == "__main__":

    print("Brain MRI Image Preprocessing Module")
    print("Image Size:", IMAGE_SIZE)
    print("Normalization: 0 to 1")
    print("Color Mode: RGB")
    print("Preprocessing module is ready!")
