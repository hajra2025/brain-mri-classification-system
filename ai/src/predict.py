
import tensorflow as tf
import numpy as np

from pathlib import Path


# Model path
MODEL_PATH = Path("ai/models/best_model.keras")

# Image settings
IMAGE_SIZE = (224, 224)

# Class names (same order as training dataset)
CLASS_NAMES = [
    "glioma",
    "meningioma",
    "no_tumor",
    "pituitary"
]


# Load trained model
print("\nLoading Brain MRI Classification Model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")


def predict_mri(image_path):

    image_path = Path(image_path)

    # Check if image exists
    if not image_path.exists():
        print("\nError: Image file not found!")
        return

    # Load and resize MRI image
    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMAGE_SIZE
    )

    # Convert image into array
    image_array = tf.keras.utils.img_to_array(image)

    # Normalize pixel values (0 to 1)
    image_array = image_array / 255.0

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Make prediction
    predictions = model.predict(image_array, verbose=0)

    # Get predicted class
    predicted_index = np.argmax(predictions[0])

    predicted_class = CLASS_NAMES[predicted_index]

    # Get confidence score
    confidence = predictions[0][predicted_index] * 100

    # Display results
    print("\n========== MRI PREDICTION RESULTS ==========")

    print("Predicted Category:", predicted_class)

    print(f"Confidence Score: {confidence:.2f}%")

    print("\n============================================")


# Main program
if __name__ == "__main__":

    print("\nBrain MRI Classification System")

    image_path = input(
        "\nEnter the complete MRI image path: "
    )

    predict_mri(image_path)
