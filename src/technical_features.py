import pandas as pd

df = pd.read_csv("dataset/cleaned_bug_reports.csv")

keywords = [
    "crash",
    "error",
    "failure",
    "exception",
    "memory",
    "connection",
    "security",
    "hang",
    "broken",
    "leak"
]

descriptions = df["Cleaned Description"].fillna("").astype(str)

for keyword in keywords:

    mask = descriptions.str.contains(
        keyword,
        case=False,
        regex=False
    )

    matching_rows = df[mask]

    percentages = (
        matching_rows["Severity Label"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print(f"\n========== {keyword.upper()} ==========")
    print(percentages.to_string())

print("\nPercentage analysis completed!")