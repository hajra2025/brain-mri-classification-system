
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from data_loader import test_dataset, class_names


# Model path
MODEL_PATH = Path("ai/models/best_model.keras")

# Results directory
RESULTS_DIR = Path("ai/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# Load trained model
print("\nLoading trained CNN model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")


# Evaluate model on test dataset
print("\nEvaluating model on test dataset...")

test_loss, test_accuracy = model.evaluate(test_dataset)

print("\n========== TEST RESULTS ==========")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")


# Get actual labels and predictions
y_true = []
y_pred = []

for images, labels in test_dataset:

    predictions = model.predict(images, verbose=0)

    actual_labels = np.argmax(labels.numpy(), axis=1)
    predicted_labels = np.argmax(predictions, axis=1)

    y_true.extend(actual_labels)
    y_pred.extend(predicted_labels)


# Calculate performance metrics
accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred, average="macro", zero_division=0
)

recall = recall_score(
    y_true, y_pred, average="macro", zero_division=0
)

f1 = f1_score(
    y_true, y_pred, average="macro", zero_division=0
)


print("\n========== PERFORMANCE METRICS ==========")

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-Score:  {f1 * 100:.2f}%")


# Classification Report
print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

print(report)


# Save classification report
with open(RESULTS_DIR / "classification_report.txt", "w") as file:
    file.write(report)


# Confusion Matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Brain MRI Classification - Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")

plt.tight_layout()

plt.savefig(RESULTS_DIR / "confusion_matrix.png")

plt.show()


# Save numerical metrics
with open(RESULTS_DIR / "evaluation_metrics.txt", "w") as file:

    file.write("Brain MRI Classification Evaluation\n\n")

    file.write(f"Test Loss: {test_loss:.4f}\n")
    file.write(f"Test Accuracy: {accuracy * 100:.2f}%\n")
    file.write(f"Precision: {precision * 100:.2f}%\n")
    file.write(f"Recall: {recall * 100:.2f}%\n")
    file.write(f"F1-Score: {f1 * 100:.2f}%\n")


print("\nEvaluation completed successfully!")
print("Results saved inside:", RESULTS_DIR)
