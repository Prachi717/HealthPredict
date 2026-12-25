# HEALTHPREDICT - FOUR MODEL TRAINING AND EVALUATION
# Models:
# 1. Logistic Regression
# 2. Random Forest
# 3. Decision Tree
# 4. Support Vector Machine (Linear SVM)
# ============================================================

from pathlib import Path
import warnings
import pickle
import joblib

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

# Assumes this file is located in HealthPredict/ml/src/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = PROJECT_ROOT / "ml"

# Update this path if your dataset has a different location.
DATASET_PATH = (
    ML_DIR
    / "datasets"
    / "Diseases_and_Symptoms_dataset.csv"
)

MODELS_DIR = ML_DIR / "models"
RESULTS_DIR = MODELS_DIR

MODELS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("HEALTHPREDICT - MODEL TRAINING")
print("=" * 60)

# ============================================================
# 2. LOAD DATASET
# ============================================================

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found:\n{DATASET_PATH}\n"
        "Please update DATASET_PATH to match your dataset location."
    )

df = pd.read_csv(DATASET_PATH)

print("\nDataset loaded successfully!")
print(f"Total records: {len(df)}")
print(f"Total columns: {len(df.columns)}")

# ============================================================
# 3. IDENTIFY TARGET COLUMN
# ============================================================

# Automatically identify the disease-label column.
possible_target_names = [
    "disease",
    "diseases",
    "prognosis",
    "diagnosis",
    "target",
    "label"
]

target_column = None

for column in df.columns:
    if column.strip().lower() in possible_target_names:
        target_column = column
        break

if target_column is None:
    raise ValueError(
        "Could not identify the disease target column.\n"
        f"Available columns: {df.columns.tolist()}\n"
        "Set target_column manually to the correct disease column."
    )

print(f"\nTarget column: {target_column}")

# ============================================================
# 4. PREPARE FEATURES AND LABELS
# ============================================================

# Remove rows without a disease label.
df = df.dropna(subset=[target_column]).copy()

X = df.drop(columns=[target_column])
y = df[target_column].astype(str)

# Remove non-numeric feature columns only if they are clearly
# not part of the symptom representation.
non_numeric_columns = X.select_dtypes(
    exclude=[np.number, "bool"]
).columns.tolist()

if non_numeric_columns:
    raise ValueError(
        "Non-numeric feature columns were found:\n"
        f"{non_numeric_columns}\n"
        "Inspect the dataset and encode these columns appropriately."
    )

# Convert symptom indicators to numeric values.
X = X.fillna(0)

# Normalize feature column names to strings.
X.columns = X.columns.astype(str)

# Make sure there are no duplicate feature names.
if X.columns.duplicated().any():
    raise ValueError("Duplicate feature column names were found.")

print(f"Number of symptoms/features: {X.shape[1]}")
print(f"Number of diseases: {y.nunique()}")

# ============================================================
# 5. CREATE GROUPS FOR LEAKAGE-SAFE SPLITTING
# ============================================================

# Group rows with identical symptom patterns.
# Identical patterns must stay together in train or test.

groups = pd.util.hash_pandas_object(
    X,
    index=False
).to_numpy()

unique_groups = np.unique(groups)

print(f"Unique symptom groups: {len(unique_groups)}")

# GroupShuffleSplit does not guarantee that every disease class
# appears in both sets. Try multiple splits until all classes
# are represented in both partitions.

all_classes = set(y.unique())
splitter = GroupShuffleSplit(
    n_splits=100,
    test_size=0.20,
    random_state=42
)

selected_split = None

for train_idx, test_idx in splitter.split(X, y, groups=groups):
    train_classes = set(y.iloc[train_idx].unique())
    test_classes = set(y.iloc[test_idx].unique())

    if train_classes == all_classes and test_classes == all_classes:
        selected_split = (train_idx, test_idx)
        break

if selected_split is None:
    raise ValueError(
        "Could not find a group-based split containing all disease "
        "classes in both training and testing sets after 100 attempts. "
        "Inspect the dataset's class distribution and symptom groups."
    )

train_idx, test_idx = selected_split

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("\nTRAINING DATA")
print("-" * 40)
print(f"Training records: {len(X_train)}")
print(f"Training diseases: {y_train.nunique()}")

print("\nTESTING DATA")
print("-" * 40)
print(f"Testing records: {len(X_test)}")
print(f"Testing diseases: {y_test.nunique()}")

# Verify there is no overlap of exact symptom patterns.
train_groups = set(groups[train_idx])
test_groups = set(groups[test_idx])

overlap = train_groups.intersection(test_groups)

print("\nLEAKAGE CHECK")
print("-" * 40)
print(f"Symptom groups in both sets: {len(overlap)}")

if overlap:
    raise RuntimeError(
        "Leakage detected: identical symptom groups occur in both sets."
    )

# ============================================================
# 6. DEFINE FOUR MACHINE LEARNING MODELS
# ============================================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

  "Random Forest": RandomForestClassifier(
            n_estimators=50,
            max_depth=25,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=2
        ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Linear SVM": make_pipeline(
        StandardScaler(),
        LinearSVC(
            C=0.1,
            max_iter=2000,
            dual=True,
            random_state=42
        )
    )
}

# ============================================================
# 7. TRAIN, EVALUATE AND SAVE EACH MODEL
# ============================================================

results = []

for model_name, model in models.items():
   

    print("\n" + "=" * 60)
    print(f"TRAINING: {model_name}")
    print("=" * 60)

    # Train model.
    model.fit(X_train, y_train)

    # Predict test labels.
    y_pred = model.predict(X_test)

    # Calculate metrics.
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    print(f"Accuracy : {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall   : {recall * 100:.2f}%")
    print(f"F1 Score : {f1 * 100:.2f}%")

    # Create a stable filename.
    filename = (
        model_name.lower()
        .replace(" ", "_")
        .replace("-", "")
        + "_sympscan.pkl"
    )

    model_path = MODELS_DIR / filename

    # Save the trained model.

    joblib.dump(model,model_path,compress=3)

    print(f"Model saved: {model_path}")

    # Save confusion matrix using a consistent class order.
    labels = sorted(all_classes)

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    cm_df = pd.DataFrame(
        cm,
        index=labels,
        columns=labels
    )

    cm_filename = (
        "confusion_matrix_"
        + model_name.lower().replace(" ", "_").replace("-", "")
        + ".csv"
    )

    cm_path = RESULTS_DIR / cm_filename
    cm_df.to_csv(cm_path, index=True)

    print(f"Confusion matrix saved: {cm_path}")

    # Store metrics.
    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

# ============================================================
# 8. MODEL PERFORMANCE COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
).reset_index(drop=True)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 60)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1 Score": "{:.4f}".format
        }
    )
)

results_path = RESULTS_DIR / "sympscan_model_results.csv"

results_df.to_csv(
    results_path,
    index=False
)

print(f"\nResults saved to: {results_path}")

# ============================================================
# 9. IDENTIFY BEST MODEL BY F1 SCORE
# ============================================================

best_model = results_df.iloc[0]

print("\n" + "=" * 60)
print("BEST MODEL BY F1 SCORE")
print("=" * 60)

print(f"Model: {best_model['Model']}")
print(f"F1 Score: {best_model['F1 Score'] * 100:.2f}%")

print("\n" + "=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)