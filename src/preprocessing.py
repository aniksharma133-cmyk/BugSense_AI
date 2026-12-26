import pandas as pd
import re
import nltk

from nltk.corpus import stopwords

# Download stopwords
nltk.download("stopwords")

# Load dataset
df = pd.read_csv("dataset/bug_reports.csv")

# Load English stopwords
stop_words = set(stopwords.words("english")) - {"no", "not", "nor"}

# Text cleaning function
def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()

    words = [word for word in words if word not in stop_words]

    return " ".join(words)


# Apply preprocessing
df["Cleaned Description"] = df["Short Description"].apply(clean_text)

# Display results
print("\nOriginal Description:")
print(df["Short Description"].head())

print("\nCleaned Description:")
print(df["Cleaned Description"].head())

# Save processed dataset
df.to_csv("dataset/cleaned_bug_reports.csv", index=False)

print("\nPreprocessing completed successfully!")