import pandas as pd

file_path = "../datasets/symptom_checker/dataset.csv"

print("===================================")
print("SYMPTOM CHECKER DATASET CHECK")
print("===================================")

# Load dataset
data = pd.read_csv(file_path, engine="python", on_bad_lines="skip")

print("\nDATASET INFORMATION")
print("-----------------------------")
print("Shape:", data.shape)
print("Columns:", data.columns.tolist())

# Missing values
print("\nMISSING VALUES")
print("-----------------------------")
print(data.isnull().sum())

# Duplicate rows
print("\nDUPLICATE ROWS")
print("-----------------------------")
print("Duplicate rows:", data.duplicated().sum())

# Unique rows
print("\nUNIQUE ROWS")
print("-----------------------------")
print("Unique rows:", len(data.drop_duplicates()))

# Disease information
print("\nDISEASE INFORMATION")
print("-----------------------------")
print("Number of diseases:", data["disease"].nunique())

print("\nDISEASE DISTRIBUTION")
print("-----------------------------")
print(data["disease"].value_counts().describe())

print("\nTOP DISEASES")
print("-----------------------------")
print(data["disease"].value_counts().head(20))

# Unique symptom combinations
print("\nSYMPTOM INFORMATION")
print("-----------------------------")
print("Unique symptom combinations:", data["symptoms"].nunique())

# Duplicate symptom combinations
print("\nDUPLICATE SYMPTOM COMBINATIONS")
print("-----------------------------")
print(
    "Duplicate symptom combinations:",
    data.duplicated(subset=["symptoms"]).sum()
)

# Sample data
print("\nSAMPLE RECORDS")
print("-----------------------------")
print(data.head(10).to_string(index=False))

print("\n===================================")
print("CHECK COMPLETED")
print("===================================")