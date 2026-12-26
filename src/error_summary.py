import pandas as pd

# Load error analysis results
df = pd.read_csv("reports/error_analysis.csv")

print("\n========== ERROR SUMMARY ==========\n")

# Actual vs Predicted comparison
summary = pd.crosstab(
    df["Actual Severity"],
    df["Predicted Severity"]
)

print(summary)

print("\n========== INCORRECT PREDICTIONS ==========\n")

errors = df[
    df["Actual Severity"] != df["Predicted Severity"]
]

print("Total test records:", len(df))
print("Incorrect predictions:", len(errors))

print(
    "Error percentage:",
    round(len(errors) / len(df) * 100, 2),
    "%"
)

print("\n========== MOST COMMON MISTAKES ==========\n")

mistakes = errors.groupby(
    ["Actual Severity", "Predicted Severity"]
).size().sort_values(ascending=False)

print(mistakes)

# Save summary
summary.to_csv("reports/error_summary.csv")

print("\nError summary saved successfully!")