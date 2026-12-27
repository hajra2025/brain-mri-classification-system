
import tensorflow as tf

from pathlib import Path

from mobilenetv2_model import (
    build_mobilenetv2_model,
    compile_mobilenetv2_model
)

from data_loader import (
    train_dataset,
    validation_dataset
)


# Model directory
MODEL_DIR = Path("ai/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# Build MobileNetV2 model
print("\nBuilding MobileNetV2 model...")

model = build_mobilenetv2_model()

# Compile model
compile_mobilenetv2_model(model)

print("MobileNetV2 model ready!")


# Callbacks
callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_DIR / "mobilenetv2_best.keras"),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=0.00001,
        verbose=1
    ),

    tf.keras.callbacks.CSVLogger(
        str(MODEL_DIR / "mobilenetv2_training_log.csv")
    )
]


# Train model
print("\nStarting MobileNetV2 training...")

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=15,
    callbacks=callbacks
)


# Save final model
model.save(MODEL_DIR / "mobilenetv2_final.keras")


print("\nMobileNetV2 training completed!")

print("Best model:", MODEL_DIR / "mobilenetv2_best.keras")

print("Final model:", MODEL_DIR / "mobilenetv2_final.keras")

print("Training log:", MODEL_DIR / "mobilenetv2_training_log.csv")
