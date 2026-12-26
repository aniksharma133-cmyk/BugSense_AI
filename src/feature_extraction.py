import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_bug_reports.csv")

# Input text and target labels
X = df["Cleaned Description"].fillna("").astype(str)
y = df["Severity Label"]

# Initialize TF-IDF
tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2)
)

# Transform text into numerical features
X_tfidf = tfidf.fit_transform(X)

# Display results
print("TF-IDF Feature Extraction Completed!")
print("\nOriginal Dataset Shape:", X.shape)
print("TF-IDF Matrix Shape:", X_tfidf.shape)

print("\nSample Feature Names:")
print(tfidf.get_feature_names_out()[:20])

# Save vectorizer
os.makedirs("models", exist_ok=True)
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")

print("\nTF-IDF Vectorizer Saved Successfully!")
