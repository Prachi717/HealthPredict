import pandas as pd
import joblib

# Load the trained model
model = joblib.load("../models/disease_prediction_model.pkl")

# Load training data to get the symptom names
data = pd.read_csv("../datasets/Training.csv")

# Remove unwanted columns
data = data.loc[:, ~data.columns.str.contains("^Unnamed")]

# Get all symptom names
symptoms = [column for column in data.columns if column != "prognosis"]

print("======================================")
print("       HEALTHPREDICT SYMPTOM CHECKER")
print("======================================")

print("\nAvailable symptoms:\n")

for i, symptom in enumerate(symptoms, start=1):
    print(f"{i}. {symptom}")

print("\n--------------------------------------")
print("Enter your symptoms separated by commas.")
print("Example: fever, cough, headache")
print("--------------------------------------")

user_input = input("\nEnter symptoms: ")

# Convert input into a list
selected_symptoms = [
    symptom.strip().lower().replace(" ", "_")
    for symptom in user_input.split(",")
]

# Create a row containing all symptoms
input_data = pd.DataFrame(0, index=[0], columns=symptoms)

# Mark selected symptoms as 1
for symptom in selected_symptoms:
    if symptom in input_data.columns:
        input_data.loc[0, symptom] = 1
    else:
        print(f"Warning: '{symptom}' is not a recognized symptom.")

# Make prediction
prediction = model.predict(input_data)

print("\n======================================")
print("Predicted disease:", prediction[0])
print("======================================")