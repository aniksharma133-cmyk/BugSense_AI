import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Load dataset
df = pd.read_csv("dataset/cleaned_bug_reports.csv")

X = df["Cleaned Description"].fillna("").astype(str)
y = df["Severity Label"]

# Technical keywords
keywords = [
    "crash",
    "failure",
    "security",
    "memory",
    "exception",
    "connection",
    "hang",
    "broken",
    "leak",
    "error"
]

# Add explicit keyword indicators to descriptions
def add_keyword_features(text):

    text = text.lower()

    indicators = []

    for keyword in keywords:
        if keyword in text:
            indicators.append("signal_" + keyword)

    return text + " " + " ".join(indicators)


X_enhanced = X.apply(add_keyword_features)

# Same train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_enhanced,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Experimental model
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

print("\nTraining keyword-enhanced model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\n========== KEYWORD MODEL RESULTS ==========")

print("Accuracy:", accuracy_score(y_test, predictions))

print("Macro F1:", f1_score(
    y_test,
    predictions,
    average="macro"
))

print("\nClassification Report:\n")

print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

# Compare against existing tuned model
baseline = joblib.load(
    "models/tuned_bug_severity_model.pkl"
)

original_test = X_test.apply(
    lambda text: " ".join(
        word for word in text.split()
        if not word.startswith("signal_")
    )
)

baseline_predictions = baseline.predict(original_test)

print("\n========== MODEL COMPARISON ==========")

print(
    "Original Tuned SVM Macro F1:",
    f1_score(y_test, baseline_predictions, average="macro")
)

print(
    "Keyword-Enhanced SVM Macro F1:",
    f1_score(y_test, predictions, average="macro")
)

# Save experimental model
joblib.dump(
    model,
    "models/keyword_feature_bug_severity_model.pkl"
)

print("\nExperimental model saved successfully!")