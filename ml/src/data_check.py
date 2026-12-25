import pandas as pd

# Load the training dataset
data = pd.read_csv("../datasets/Training.csv")

# Remove unwanted columns
data = data.loc[:, ~data.columns.str.contains("^Unnamed")]

# Separate symptoms from disease
symptom_columns = data.drop("prognosis", axis=1)

print("===================================")
print("DATASET INFORMATION")
print("===================================")

print("Total records:", len(data))
print("Total symptoms:", len(symptom_columns.columns))
print("Total diseases:", data["prognosis"].nunique())

# Count unique symptom patterns
unique_patterns = symptom_columns.drop_duplicates()

print("\nTotal unique symptom patterns:", len(unique_patterns))

print("\n===================================")
print("UNIQUE PATTERNS PER DISEASE")
print("===================================")

# Count unique symptom patterns for each disease
patterns_per_disease = (
    data.groupby("prognosis")[symptom_columns.columns.tolist()]
    .apply(lambda x: x.drop_duplicates().shape[0])
)

print(patterns_per_disease.sort_values())

print("\n===================================")
print("SUMMARY")
print("===================================")

print("Minimum unique patterns for a disease:",
      patterns_per_disease.min())

print("Maximum unique patterns for a disease:",
      patterns_per_disease.max())

print("Average unique patterns per disease:",
      round(patterns_per_disease.mean(), 2))