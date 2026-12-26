import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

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

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=15000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )),
    ("svm", LinearSVC(
        class_weight="balanced",
        max_iter=3000
    ))
])

param_grid = {
    "svm__C": [0.1, 1.0, 10.0]
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=3,
    scoring="f1_macro",
    n_jobs=-1,
    verbose=2
)

print("\nStarting Hyperparameter Tuning...")

grid_search.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross Validation Macro F1:")
print(grid_search.best_score_)

best_model = grid_search.best_estimator_

predictions = best_model.predict(X_test)

print("\nTest Classification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

joblib.dump(
    best_model,
    "models/tuned_bug_severity_model.pkl"
)

print("\nTuned model saved successfully!")