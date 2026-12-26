import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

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

# Load tuned model
model = joblib.load("models/tuned_bug_severity_model.pkl")

print("\nGenerating SVM decision scores...")

# Get decision scores
scores = model.decision_function(X_test)

classes = model.classes_

print("\nClasses:", classes)
print("Decision score shape:", scores.shape)

# Original predictions
original_predictions = model.predict(X_test)

print("\nOriginal Macro F1:",
      f1_score(y_test, original_predictions, average="macro"))

# Apply score adjustment
adjusted_scores = scores.copy()
adjustments = {
    "blocker": 0.0,
    "critical": 0.0,
    "major": 0.20,
    "minor": 0.20,
    "normal": 0.0,
    "trivial": 0.0

}

for index, class_name in enumerate(classes):
    adjusted_scores[:, index] += adjustments[class_name]

# Generate adjusted predictions
adjusted_predictions = classes[adjusted_scores.argmax(axis=1)]

print("\n========== ADJUSTED MODEL RESULTS ==========")

print("Accuracy:",
      accuracy_score(y_test, adjusted_predictions))

print("Macro F1:",
      f1_score(y_test, adjusted_predictions, average="macro"))

print("\nClassification Report:\n")

print(classification_report(
    y_test,
    adjusted_predictions,
    zero_division=0
))