import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    log_loss
)

print("Loading dataset...")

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

print("\nLoading models...")

original_model = joblib.load(
    "models/optimized_bug_severity_model.pkl"
)

calibrated_model = joblib.load(
    "models/calibrated_bug_severity_model.pkl"
)

print("\nEvaluating Original Linear SVM...")

original_predictions = original_model.predict(X_test)

original_accuracy = accuracy_score(
    y_test, original_predictions
)

original_f1 = f1_score(
    y_test,
    original_predictions,
    average="macro"
)

print("\nEvaluating Calibrated Linear SVM...")

calibrated_predictions = calibrated_model.predict(X_test)

calibrated_probabilities = calibrated_model.predict_proba(X_test)

calibrated_accuracy = accuracy_score(
    y_test, calibrated_predictions
)

calibrated_f1 = f1_score(
    y_test,
    calibrated_predictions,
    average="macro"
)

calibrated_logloss = log_loss(
    y_test,
    calibrated_probabilities,
    labels=calibrated_model.classes_
)

print("\n========== MODEL COMPARISON ==========")

print("\nOriginal Linear SVM")
print("Accuracy:", round(original_accuracy, 4))
print("Macro F1:", round(original_f1, 4))

print("\nCalibrated Linear SVM")
print("Accuracy:", round(calibrated_accuracy, 4))
print("Macro F1:", round(calibrated_f1, 4))
print("Log Loss:", round(calibrated_logloss, 4))

print("\n========== CALIBRATED CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        calibrated_predictions,
        zero_division=0
    )
)

print("\nEvaluation completed successfully!")