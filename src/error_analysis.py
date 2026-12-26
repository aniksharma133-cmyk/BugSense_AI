import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

print("Loading dataset...")

df = pd.read_csv("dataset/cleaned_bug_reports.csv")

X = df["Cleaned Description"].fillna("").astype(str)
y = df["Severity Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nLoading tuned model...")

model = joblib.load(
    "models/tuned_bug_severity_model.pkl"
)

predictions = model.predict(X_test)

results = pd.DataFrame({
    "Actual Severity": y_test.values,
    "Predicted Severity": predictions,
    "Bug Description": X_test.values
})

print("\nMajor predicted as Normal:")
major_errors = results[
    (results["Actual Severity"] == "major") &
    (results["Predicted Severity"] == "normal")
]

print(major_errors.head(10).to_string(index=False))

print("\nMinor predicted as Normal:")
minor_errors = results[
    (results["Actual Severity"] == "minor") &
    (results["Predicted Severity"] == "normal")
]

print(minor_errors.head(10).to_string(index=False))

print("\nBlocker predicted as Normal:")
blocker_errors = results[
    (results["Actual Severity"] == "blocker") &
    (results["Predicted Severity"] == "normal")
]

print(blocker_errors.head(10).to_string(index=False))

results.to_csv(
    "reports/error_analysis.csv",
    index=False
)

print("\nError analysis saved successfully!")