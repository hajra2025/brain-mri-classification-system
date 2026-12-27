
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Training history file
HISTORY_PATH = Path("ai/models/training_log.csv")

# Graph saving directory
GRAPH_DIR = Path("ai/graphs")
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

# Read training history
history = pd.read_csv(HISTORY_PATH)

print("\nTraining History:")
print(history.head())

# Display available columns
print("\nAvailable Columns:")
print(history.columns.tolist())


# Graph 1: Training and Validation Accuracy
plt.figure(figsize=(8, 5))

plt.plot(history["accuracy"], label="Training Accuracy")
plt.plot(history["val_accuracy"], label="Validation Accuracy")

plt.title("CNN Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.savefig(GRAPH_DIR / "accuracy_graph.png")
plt.show()


# Graph 2: Training and Validation Loss
plt.figure(figsize=(8, 5))

plt.plot(history["loss"], label="Training Loss")
plt.plot(history["val_loss"], label="Validation Loss")

plt.title("CNN Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig(GRAPH_DIR / "loss_graph.png")
plt.show()


# Graph 3: Training Accuracy Only
plt.figure(figsize=(8, 5))

plt.plot(history["accuracy"], label="Training Accuracy")

plt.title("CNN Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.savefig(GRAPH_DIR / "training_accuracy.png")
plt.show()


# Graph 4: Validation Accuracy Only
plt.figure(figsize=(8, 5))

plt.plot(history["val_accuracy"], label="Validation Accuracy")

plt.title("CNN Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.savefig(GRAPH_DIR / "validation_accuracy.png")
plt.show()


print("\nAll graphs generated successfully!")
print("Graphs saved inside:", GRAPH_DIR)
