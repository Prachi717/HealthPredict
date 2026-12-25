import json
from pathlib import Path
import warnings
from flask import Flask, render_template, request
import pandas as pd
import joblib

# Suppress scikit-learn version warnings for a clean terminal output
warnings.filterwarnings("ignore", category=UserWarning)

app = Flask(__name__)

# ==========================================
# Load Paths and Dataset
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "ml" / "datasets" / "Diseases_and_Symptoms_dataset.csv"

data = pd.read_csv(DATASET_PATH)
data = data.loc[:, ~data.columns.str.contains("^Unnamed")]

disease_column = "diseases"
symptom_columns = [col for col in data.columns if col != disease_column]

# ==========================================
# Load Trained Model & Disease Info JSON
# ==========================================
MODEL_PATH = PROJECT_ROOT / "ml" / "models" / "logistic_regression_sympscan.pkl"
model = joblib.load(MODEL_PATH)

INFO_PATH = PROJECT_ROOT / "ml" / "datasets" / "disease_info.json"
disease_info = {}

if INFO_PATH.exists():
    with open(INFO_PATH, "r", encoding="utf-8") as f:
        disease_info = json.load(f)

# ==========================================
# Routes
# ==========================================
@app.route("/")
def index():
    return render_template("index.html", symptoms=symptom_columns)

@app.route("/analysis")
def analysis():
    return render_template("analysis.html")

@app.route("/predict", methods=["POST"])
def predict():
    selected_symptoms = request.form.getlist("symptoms")

    if len(selected_symptoms) == 0:
        return render_template(
            "result.html",
            prediction=None,
            symptoms=[],
            probabilities=[],
            info=None,
            error="Please select at least one symptom."
        )

    # Input matrix matching 230 features
    input_data = pd.DataFrame(0, index=[0], columns=symptom_columns)
    for symptom in selected_symptoms:
        if symptom in symptom_columns:
            input_data.loc[0, symptom] = 1

    prediction = model.predict(input_data)[0]

    probabilities_raw = model.predict_proba(input_data)[0]
    classes = model.classes_
    sorted_indices = probabilities_raw.argsort()[::-1]

    probabilities = [
        {
            "disease": classes[idx],
            "percentage": round(probabilities_raw[idx] * 100, 2)
        }
        for idx in sorted_indices[:3]
    ]

    # Robust multi-fallback disease lookup logic
    pred_str = str(prediction).strip()
    fallback_info = {
        "description": f"{pred_str.replace('_', ' ').title()} is a medical condition identified in the dataset.",
        "precautions": [
            "Monitor your symptoms closely",
            "Maintain proper hydration and rest",
            "Consult a medical professional for evaluation"
        ],
        "remedies": [
            "Nutrient-dense balanced diet",
            "7 to 9 hours of quality sleep"
        ],
        "specialist": "General Physician"
    }

    info = disease_info.get(
        pred_str,
        disease_info.get(
            pred_str.lower(),
            disease_info.get(pred_str.replace(" ", "_"), fallback_info)
        )
    )

    return render_template(
        "result.html",
        prediction=prediction,
        symptoms=selected_symptoms,
        probabilities=probabilities,
        info=info,
        error=None
    )

if __name__ == "__main__":
    print("\n===================================")
    print("HEALTHPREDICT WEB APPLICATION")
    print("===================================")
    print("Number of symptoms:", len(symptom_columns))
    print("Number of diseases:", data[disease_column].nunique())
    print("Model Loaded Successfully!")
    print("Running on: http://127.0.0.1:5000/")
    print("===================================\n")
    app.run(host="127.0.0.1", port=5000, debug=True)