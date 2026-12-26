import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# Load dataset
df = pd.read_csv("dataset/cleaned_bug_reports.csv")

X = df["Cleaned Description"].fillna("").astype(str)
y = df["Severity Label"]

# Same train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load optimized model
model = joblib.load(
    "models/tuned_bug_severity_model.pkl"
)

# Predictions
y_pred = model.predict(X_test)

# Confusion matrix
labels = [
    "blocker",
    "critical",
    "major",
    "minor",
    "normal",
    "trivial"
]

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

# Plot
plt.figure(figsize=(10, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("Bug Severity Prediction - Confusion Matrix")
plt.xlabel("Predicted Severity")
plt.ylabel("Actual Severity")

plt.tight_layout()

os.makedirs("reports", exist_ok=True)

plt.savefig(
    "reports/confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nConfusion Matrix Generated Successfully!")