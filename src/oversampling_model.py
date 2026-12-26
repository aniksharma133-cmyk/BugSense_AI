import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score, f1_score

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler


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

print("\nOriginal training distribution:")
print(y_train.value_counts())

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=15000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )),

    ("oversampler", RandomOverSampler(
        sampling_strategy={
            "blocker": 3000,
            "major": 4000,
            "minor": 3000,
            "trivial": 3000
        },
        random_state=42
    )),

    ("svm", LinearSVC(
        C=0.1,
        max_iter=3000
    ))
])

print("\nTraining oversampling model...")

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, predictions))

print("Macro F1:", f1_score(
    y_test,
    predictions,
    average="macro"
))

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

joblib.dump(
    pipeline,
    "models/oversampled_bug_severity_model.pkl"
)

print("\nOversampled model saved successfully!")