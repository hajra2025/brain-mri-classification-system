
import tensorflow as tf
from pathlib import Path

# Dataset paths
DATA_DIR = Path("ai/data")

TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"

# Image settings
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# Load training dataset (80%)
train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    validation_split=0.2,
    subset="training",
    seed=SEED,
    shuffle=True
)

# Load validation dataset (20%)
validation_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    shuffle=True
)

# Load separate testing dataset
test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

# Get class names
class_names = train_dataset.class_names

# Normalization
normalization_layer = tf.keras.layers.Rescaling(1./255)

train_dataset = train_dataset.map(
    lambda images, labels: (normalization_layer(images), labels),
    num_parallel_calls=tf.data.AUTOTUNE
)

validation_dataset = validation_dataset.map(
    lambda images, labels: (normalization_layer(images), labels),
    num_parallel_calls=tf.data.AUTOTUNE
)

test_dataset = test_dataset.map(
    lambda images, labels: (normalization_layer(images), labels),
    num_parallel_calls=tf.data.AUTOTUNE
)

# Optimize dataset loading
train_dataset = train_dataset.prefetch(
    buffer_size=tf.data.AUTOTUNE
)

validation_dataset = validation_dataset.prefetch(
    buffer_size=tf.data.AUTOTUNE
)

test_dataset = test_dataset.prefetch(
    buffer_size=tf.data.AUTOTUNE
)

# Verify datasets
print("\nClasses:", class_names)

for images, labels in train_dataset.take(1):
    print("\nTraining batch shape:", images.shape)
    print("Training labels shape:", labels.shape)
    print("Minimum pixel value:", float(tf.reduce_min(images)))
    print("Maximum pixel value:", float(tf.reduce_max(images)))

print("\nTraining dataset ready!")
print("Validation dataset ready!")
print("Testing dataset ready!")
