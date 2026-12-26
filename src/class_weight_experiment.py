import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report

df = pd.read_csv("dataset/cleaned_bug_reports.csv")

X = df["Cleaned Description"].fillna("").astype(str)
y = df["Severity Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

class_weights = {
    "normal": 1,
    "critical": 2,
    "major": 5,
    "minor": 5,
    "trivial": 5,
    "blocker": 5
}

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=15000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )),
    ("svm", LinearSVC(
        C=0.1,
        class_weight=class_weights,
        max_iter=3000
    ))
])

print("Training class-weight experiment...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, predictions))
print("Macro F1:", f1_score(y_test, predictions, average="macro"))

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

joblib.dump(model, "models/class_weight_bug_severity_model.pkl")

print("\nClass-weight model saved successfully!")