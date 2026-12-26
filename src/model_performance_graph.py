import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# Model performance data
data = {
    "Model": [
        "Logistic Regression",
        "Naive Bayes",
        "Linear SVM",
        "Optimized SVM",
        "Tuned SVM",
        "Random Oversampling",
        "Class Weight",
        "SMOTE",
        "Keyword Enhanced",
        "Validation Based SVM"
    ],

    "Accuracy": [
        0.5061,
        0.8357,
        0.7262,
        0.7347,
        0.7980,
        0.8417,
        0.8380,
        0.8403,
        0.7975,
        0.7735
    ],

    "Macro F1": [
        0.3214,
        0.3043,
        0.3680,
        0.3759,
        0.3963,
        0.3452,
        0.3691,
        0.3276,
        0.3938,
        0.3944
    ]
}

df = pd.DataFrame(data)

# Create output directory
os.makedirs("reports", exist_ok=True)

# Save performance data
df.to_csv("reports/all_model_performance.csv", index=False)

# Plot graph
x = np.arange(len(df))
width = 0.35

plt.figure(figsize=(16, 8))

plt.bar(
    x - width / 2,
    df["Accuracy"],
    width,
    label="Accuracy"
)

plt.bar(
    x + width / 2,
    df["Macro F1"],
    width,
    label="Macro F1"
)

plt.xlabel("Machine Learning Models")
plt.ylabel("Performance Score")
plt.title("Software Bug Severity Prediction - Model Comparison")

plt.xticks(
    x,
    df["Model"],
    rotation=35,
    ha="right"
)

plt.ylim(0, 1)
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

# Save graph
plt.savefig(
    "reports/model_performance_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nModel comparison graph saved successfully!")
print("Location: reports/model_performance_comparison.png")