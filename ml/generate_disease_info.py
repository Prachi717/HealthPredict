import json
from pathlib import Path
import pandas as pd

# Automatically locate project root folder regardless of current terminal directory
CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[1]

DATASET_PATH = PROJECT_ROOT / "ml" / "datasets" / "Diseases_and_Symptoms_dataset.csv"

# Read dataset to fetch all unique disease names
data = pd.read_csv(DATASET_PATH)
diseases = data["diseases"].unique()

custom_knowledge = {
    "panic disorder": {
        "description": "A type of anxiety disorder characterized by sudden, unexpected episodes of intense fear accompanied by shortness of breath and heart palpitations.",
        "precautions": [
            "Avoid stimulants like caffeine, nicotine, and alcohol",
            "Practice daily deep breathing techniques (e.g., 4-7-8 breathing)",
            "Maintain a consistent daily sleep schedule"
        ],
        "remedies": [
            "Mindfulness and grounding exercises (5-4-3-2-1 technique)",
            "Warm chamomile or green tea",
            "Light daily yoga or physical walking"
        ],
        "specialist": "Psychiatrist / Clinical Psychologist"
    },
    "anxiety": {
        "description": "A mental health condition marked by persistent feelings of worry, nervousness, or apprehension that interfere with daily activities.",
        "precautions": [
            "Identify and manage major emotional or environmental stress triggers",
            "Limit coffee and energy drink consumption",
            "Establish structured daily routines"
        ],
        "remedies": [
            "Guided daily meditation",
            "Epsom salt baths for physical relaxation",
            "Journaling daily thoughts and triggers"
        ],
        "specialist": "General Physician / Therapist"
    },
    "depression": {
        "description": "A mood disorder causing persistent feelings of sadness, fatigue, and reduced interest in routine daily activities.",
        "precautions": [
            "Avoid social withdrawal and isolation",
            "Maintain regular sleep-wake cycles",
            "Avoid alcohol and self-medication"
        ],
        "remedies": [
            "Morning sunlight exposure for 15-20 minutes",
            "Regular light aerobic exercise or walking",
            "Connecting regularly with supportive family and friends"
        ],
        "specialist": "Psychiatrist / Mental Health Counselor"
    }
}

disease_db = {}

for d in diseases:
    raw_disease = str(d).strip()
    key_lower = raw_disease.lower()
    clean_name = raw_disease.replace("_", " ").title()

    if key_lower in custom_knowledge:
        info_data = custom_knowledge[key_lower]
    else:
        info_data = {
            "description": f"{clean_name} is a medical condition identified in the dataset through specific combinations of binary symptom indicators.",
            "precautions": [
                f"Monitor progression of {clean_name.lower()} symptoms closely",
                "Ensure proper hydration and adequate physical rest",
                "Seek medical evaluation before starting any self-medication"
            ],
            "remedies": [
                "Maintain a nutrient-dense, well-balanced diet",
                "Ensure 7 to 9 hours of quality restorative sleep nightly",
                "Avoid physical overexertion until symptoms resolve"
            ],
            "specialist": "General Physician / Relevant Specialist"
        }

    disease_db[raw_disease] = info_data
    disease_db[key_lower] = info_data
    disease_db[raw_disease.replace(" ", "_")] = info_data

output_file = PROJECT_ROOT / "ml" / "datasets" / "disease_info.json"
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(disease_db, f, indent=4)

print(f"Successfully generated disease_info.json for all {len(diseases)} dataset diseases!")