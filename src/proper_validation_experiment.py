import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Load dataset
print("Loading dataset...")

df = pd.read_csv("dataset/cleaned_bug_reports.csv")

X = df["Cleaned Description"].fillna("").astype(str)
y = df["Severity Label"]

# Split 1: 80% development, 20% final test
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Split 2: 60% training, 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.25,
    random_state=42,
    stratify=y_dev
)

print("\n========== DATA SPLIT ==========")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# Create model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=15000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )),
    ("svm", LinearSVC(
        C=0.1,
        class_weight="balanced",
        max_iter=3000
    ))
])

# Train only on training data
print("\nTraining SVM model...")

model.fit(X_train, y_train)

# Validation decision scores
print("\nGenerating validation scores...")

val_scores = model.decision_function(X_val)
classes = model.classes_

# Search score adjustments on validation set
adjustment_values = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]

results = []

for major_adj in adjustment_values:
    for minor_adj in adjustment_values:

        adjusted_scores = val_scores.copy()

        major_index = list(classes).index("major")
        minor_index = list(classes).index("minor")

        adjusted_scores[:, major_index] += major_adj
        adjusted_scores[:, minor_index] += minor_adj

        predictions = classes[adjusted_scores.argmax(axis=1)]

        macro_f1 = f1_score(
            y_val,
            predictions,
            average="macro"
        )

        accuracy = accuracy_score(y_val, predictions)

        results.append({
            "Major Adjustment": major_adj,
            "Minor Adjustment": minor_adj,
            "Accuracy": accuracy,
            "Macro F1": macro_f1
        })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Macro F1",
    ascending=False
)

print("\n========== TOP 10 VALIDATION RESULTS ==========")
print(results_df.head(10).to_string(index=False))

# Select best validation adjustment
best = results_df.iloc[0]

best_major = best["Major Adjustment"]
best_minor = best["Minor Adjustment"]

print("\n========== BEST ADJUSTMENT ==========")
print("Major:", best_major)
print("Minor:", best_minor)
print("Validation Macro F1:", best["Macro F1"])

# Final test evaluation
print("\nEvaluating on untouched test data...")

test_scores = model.decision_function(X_test)

major_index = list(classes).index("major")
minor_index = list(classes).index("minor")

test_scores[:, major_index] += best_major
test_scores[:, minor_index] += best_minor

test_predictions = classes[test_scores.argmax(axis=1)]

print("\n========== FINAL TEST RESULTS ==========")

print("Accuracy:", accuracy_score(y_test, test_predictions))

print("Macro F1:", f1_score(
    y_test,
    test_predictions,
    average="macro"
))

print("\nClassification Report:\n")

print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))

# Save experiment results
joblib.dump(
    model,
    "models/validation_experiment_model.pkl"
)

results_df.to_csv(
    "reports/validation_adjustment_results.csv",
    index=False
)

print("\nModel and validation results saved successfully!")