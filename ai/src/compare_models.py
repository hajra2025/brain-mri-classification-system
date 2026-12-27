
import matplotlib.pyplot as plt
from pathlib import Path
import csv

# Actual evaluation results
models = ["Custom CNN", "MobileNetV2"]

metrics = {
    "Accuracy": [94.40, 92.90],
    "Precision": [94.35, 93.70],
    "Recall": [94.89, 93.43],
    "F1-Score": [94.56, 93.45]
}

# Create output folder
RESULTS_DIR = Path("ai/results/model_comparison")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Save comparison CSV
csv_path = RESULTS_DIR / "model_comparison.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Metric", "Custom CNN (%)", "MobileNetV2 (%)"])

    for metric, values in metrics.items():
        writer.writerow([metric, values[0], values[1]])

# Generate comparison graph
metric_names = list(metrics.keys())
cnn_scores = [metrics[m][0] for m in metric_names]
mobile_scores = [metrics[m][1] for m in metric_names]

x = range(len(metric_names))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    [i - width / 2 for i in x],
    cnn_scores,
    width,
    label="Custom CNN"
)

plt.bar(
    [i + width / 2 for i in x],
    mobile_scores,
    width,
    label="MobileNetV2"
)

plt.xlabel("Evaluation Metrics")
plt.ylabel("Score (%)")
plt.title("Custom CNN vs MobileNetV2 Performance Comparison")
plt.xticks(list(x), metric_names)
plt.ylim(80, 100)
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()

plt.savefig(RESULTS_DIR / "model_comparison.png")
plt.show()

# Save comparison report
with open(RESULTS_DIR / "comparison_report.txt", "w") as file:
    file.write("BRAIN MRI CLASSIFICATION - MODEL COMPARISON\n\n")

    for metric, values in metrics.items():
        file.write(
            f"{metric}:\n"
            f"Custom CNN: {values[0]}%\n"
            f"MobileNetV2: {values[1]}%\n\n"
        )

    file.write("FINAL CONCLUSION:\n")
    file.write(
        "Custom CNN achieved better performance than MobileNetV2 "
        "on the test dataset across all four evaluation metrics.\n"
    )

print("\n========== MODEL COMPARISON ==========")

for metric, values in metrics.items():
    print(
        f"{metric}: CNN = {values[0]}% | "
        f"MobileNetV2 = {values[1]}%"
    )

print("\nCustom CNN performed better on this test dataset.")
print("Comparison completed successfully!")
print("Results saved inside:", RESULTS_DIR)
