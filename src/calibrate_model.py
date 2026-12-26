import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV

print("Loading dataset...")

df = pd.read_csv("dataset/cleaned_bug_reports.csv")

X = df["Cleaned Description"].fillna("").astype(str)
y = df["Severity Label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Loading optimized Linear SVM model...")

base_model = joblib.load(
    "models/optimized_bug_severity_model.pkl"
)

print("Calibrating model...")

calibrated_model = CalibratedClassifierCV(
    estimator=base_model,
    method="sigmoid",
    cv=3
)

calibrated_model.fit(X_train, y_train)

# Save calibrated model
joblib.dump(
    calibrated_model,
    "models/calibrated_bug_severity_model.pkl"
)

print("\nCalibration completed successfully!")
print("Calibrated model saved.")

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))