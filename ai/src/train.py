
import tensorflow as tf
from pathlib import Path

# Import existing model and datasets
from model import build_cnn_model, compile_cnn_model

from data_loader import (
    train_dataset,
    validation_dataset,
    class_names
)


# Create model saving directory
MODEL_DIR = Path("ai/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# Build CNN model
model = build_cnn_model()

# Compile model
model = compile_cnn_model(model)


# Display model information
print("\nCNN Model Ready for Training!")
print("Classes:", class_names)
model.summary()


# Training callbacks
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=str(MODEL_DIR / "best_model.keras"),
    monitor="val_loss",
    save_best_only=True,
    mode="min",
    verbose=1
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=0.000001,
    verbose=1
)

csv_logger = tf.keras.callbacks.CSVLogger(
    str(MODEL_DIR / "training_log.csv")
)


# Start training
print("\nStarting CNN Model Training...\n")

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=20,
    callbacks=[
        early_stopping,
        model_checkpoint,
        reduce_lr,
        csv_logger
    ]
)


# Save final model
model.save(MODEL_DIR / "final_model.keras")


print("\nTraining Completed Successfully!")

print("\nBest model saved at:")
print(MODEL_DIR / "best_model.keras")

print("\nFinal model saved at:")
print(MODEL_DIR / "final_model.keras")

print("\nTraining history saved at:")
print(MODEL_DIR / "training_log.csv")
