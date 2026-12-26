import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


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

model = ImbPipeline([
    ("tfidf", TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )),

    ("smote", SMOTE(
        sampling_strategy={
            "blocker": 2000,
            "major": 4000,
            "minor": 3000,
            "trivial": 2500
        },
        random_state=42,
        k_neighbors=3
    )),

    ("svm", LinearSVC(
        C=0.1,
        max_iter=3000
    ))
])

print("\nTraining SMOTE model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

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
    model,
    "models/smote_bug_severity_model.pkl"
)

print("\nSMOTE model saved successfully!")