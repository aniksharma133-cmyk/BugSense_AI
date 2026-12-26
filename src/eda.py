import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/bug_reports.csv")

print("=" * 50)
print("SOFTWARE BUG SEVERITY - DATA ANALYSIS")
print("=" * 50)

# Dataset information
print("\nDataset Shape:", df.shape)

print("\nDataset Information:")
print(df.info())

# Severity distribution
severity_counts = df["Severity Label"].value_counts()

print("\nSeverity Distribution:")
print(severity_counts)

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

# Visualization
plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    x="Severity Label",
    order=severity_counts.index
)

plt.title("Distribution of Software Bug Severity")
plt.xlabel("Bug Severity")
plt.ylabel("Number of Bug Reports")

plt.tight_layout()

plt.savefig("reports/severity_distribution.png")

plt.show()

print("\nEDA completed successfully!")