import pandas as pd

file_path = "../datasets/Diseases_and_Symptoms_dataset.csv"

print("===================================")
print("SYMSCAN DATASET CHECK")
print("===================================")

data = pd.read_csv(file_path)

# Remove accidental unnamed columns if present
data = data.loc[:, ~data.columns.str.contains("^Unnamed")]

# Disease column
disease_column = "diseases"

# Symptom columns
symptom_columns = [col for col in data.columns if col != disease_column]

print("\nDATASET INFORMATION")
print("-----------------------------")
print("Rows:", len(data))
print("Columns:", len(data.columns))
print("Number of symptom columns:", len(symptom_columns))

print("\nMISSING VALUES")
print("-----------------------------")
print("Total missing values:", data.isnull().sum().sum())

print("\nDUPLICATE FULL ROWS")
print("-----------------------------")
print("Duplicate rows:", data.duplicated().sum())

print("\nUNIQUE FULL ROWS")
print("-----------------------------")
print("Unique rows:", len(data.drop_duplicates()))

print("\nDISEASE INFORMATION")
print("-----------------------------")
print("Number of diseases:", data[disease_column].nunique())

print("\nDISEASE LIST")
print("-----------------------------")
print(data[disease_column].unique())

print("\nDISEASE DISTRIBUTION")
print("-----------------------------")
print(data[disease_column].value_counts().describe())

print("\nTOP DISEASES")
print("-----------------------------")
print(data[disease_column].value_counts().head(30))

print("\nUNIQUE SYMPTOM PATTERNS")
print("-----------------------------")

unique_patterns = data[symptom_columns].drop_duplicates()

print("Total unique symptom patterns:", len(unique_patterns))

print("\nDUPLICATE SYMPTOM PATTERNS")
print("-----------------------------")

duplicate_patterns = (
    len(data) - len(unique_patterns)
)

print("Duplicate symptom patterns:", duplicate_patterns)

duplicate_percentage = (duplicate_patterns / len(data)) * 100

print(
    "Duplicate symptom pattern percentage:",
    round(duplicate_percentage, 2),
    "%"
)

print("\nUNIQUE SYMPTOM PATTERNS PER DISEASE")
print("-----------------------------")

patterns_per_disease = (
    data.groupby(disease_column)[symptom_columns]
    .apply(lambda x: x.drop_duplicates().shape[0])
)

print(patterns_per_disease.sort_values().to_string())

print("\nSUMMARY")
print("-----------------------------")

print("Total records:", len(data))
print("Unique full records:", len(data.drop_duplicates()))
print("Unique symptom patterns:", len(unique_patterns))
print("Number of diseases:", data[disease_column].nunique())
print("Number of symptoms:", len(symptom_columns))

print(
    "Minimum unique patterns per disease:",
    patterns_per_disease.min()
)

print(
    "Maximum unique patterns per disease:",
    patterns_per_disease.max()
)

print(
    "Average unique patterns per disease:",
    round(patterns_per_disease.mean(), 2)
)
print("\nSYMPTOM PATTERN LABEL CONSISTENCY")
print("-----------------------------")

pattern_diseases = (
    data.groupby(symptom_columns)[disease_column]
    .agg(lambda x: list(x.unique()))
)

conflicting_patterns = pattern_diseases[
    pattern_diseases.apply(len) > 1
]

print(
    "Symptom patterns associated with multiple diseases:",
    len(conflicting_patterns)
)

if len(conflicting_patterns) == 0:
    print("Result: No conflicting symptom patterns found.")
else:
    print("Result: Some symptom patterns have multiple disease labels.")

    print("\nExample conflicting disease labels:")
    for diseases in conflicting_patterns.head(5):
        print("-", diseases)