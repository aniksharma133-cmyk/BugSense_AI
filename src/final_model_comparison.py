import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

# Load dataset
print("Loading dataset...")

df = pd.read_csv("dataset/cleaned_bug_reports.csv")

X = df["Cleaned Description"].fillna("").astype(str)
y = df["Severity Label"]

# Recreate the same 80/20 split
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load both models
print("\nLoading models...")

original_model = joblib.load(
    "models/tuned_bug_severity_model.pkl"
)

validation_model = joblib.load(
    "models/validation_experiment_model.pkl"
)

# Original tuned model predictions
print("\nEvaluating original tuned SVM...")

original_predictions = original_model.predict(X_test)

# Validation model decision scores
print("\nEvaluating validation-based SVM...")

scores = validation_model.decision_function(X_test)

classes = validation_model.classes_

# Apply validation-selected adjustments
major_index = list(classes).index("major")
minor_index = list(classes).index("minor")

scores[:, major_index] += 0.25
scores[:, minor_index] += 0.10

adjusted_predictions = classes[scores.argmax(axis=1)]

# Results function
def evaluate_model(name, predictions):

    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted"
    )

    print(f"\n========== {name} ==========")

    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Weighted F1:", round(weighted_f1, 4))

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1
    }


# Evaluate both models
results = []

results.append(
    evaluate_model(
        "Original Tuned SVM",
        original_predictions
    )
)

results.append(
    evaluate_model(
        "Validation-Based SVM",
        adjusted_predictions
    )
)

# Save comparison
comparison = pd.DataFrame(results)

comparison.to_csv(
    "reports/final_model_comparison.csv",
    index=False
)

print("\n========== FINAL COMPARISON TABLE ==========")

print(comparison.to_string(index=False))

print("\nComparison saved successfully!")