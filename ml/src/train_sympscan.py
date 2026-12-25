import pandas as pd
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

print("===================================")
print("SYMSCAN MODEL TRAINING")
print("===================================")

# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

data = pd.read_csv("../datasets/Diseases_and_Symptoms_dataset.csv")

# Remove accidental unnamed columns
data = data.loc[:, ~data.columns.str.contains("^Unnamed")]

print("\nDataset loaded successfully!")

print("Total records:", len(data))
print("Total columns:", len(data.columns))

# --------------------------------------------------
# 2. SEPARATE FEATURES AND TARGET
# --------------------------------------------------

disease_column = "diseases"

X = data.drop(disease_column, axis=1)
y = data[disease_column]

print("Number of symptoms:", X.shape[1])
print("Number of diseases:", y.nunique())

# --------------------------------------------------
# 3. CREATE GROUPS FROM EXACT SYMPTOM PATTERNS
# --------------------------------------------------
#
# Rows with exactly the same symptoms receive
# the same group number.
#
# This prevents the same symptom pattern from
# appearing in BOTH training and testing data.
# --------------------------------------------------

groups = pd.util.hash_pandas_object(X, index=False)

print("\nUnique symptom groups:", groups.nunique())

# --------------------------------------------------
# 4. LEAKAGE-SAFE TRAIN / TEST SPLIT
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

print("\nTRAINING DATA")
print("-----------------------------")
print("Training records:", len(X_train))
print("Training diseases:", y_train.nunique())

print("\nTESTING DATA")
print("-----------------------------")
print("Testing records:", len(X_test))
print("Testing diseases:", y_test.nunique())

# Check that no exact symptom group occurs
# in both training and testing.
train_groups = set(groups.iloc[train_indices])
test_groups = set(groups.iloc[test_indices])

overlap = train_groups.intersection(test_groups)

print("\nLEAKAGE CHECK")
print("-----------------------------")
print("Symptom groups in both train and test:", len(overlap))

# --------------------------------------------------
# 5. DEFINE MODELS
# --------------------------------------------------

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    )
}

# --------------------------------------------------
# 6. TRAIN AND EVALUATE
# --------------------------------------------------

results = []

for name, model in models.items():

    print("\n===================================")
    print("TRAINING:", name)
    print("===================================")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    print("Accuracy :", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall   :", round(recall * 100, 2), "%")
    print("F1 Score :", round(f1 * 100, 2), "%")

    # --------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=sorted(y.unique())
    )

    # Save confusion matrix as CSV
    safe_name = name.lower().replace(" ", "_")

    cm_df = pd.DataFrame(
        cm,
        index=sorted(y.unique()),
        columns=sorted(y.unique())
    )

    cm_df.to_csv(
        f"../models/confusion_matrix_{safe_name}.csv"
    )

    print(
        "Confusion matrix saved:",
        f"confusion_matrix_{safe_name}.csv"
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    # Save each trained model
    joblib.dump(
        model,
        f"../models/{safe_name}_sympscan.pkl"
    )

    print(
        "Model saved:",
        f"{safe_name}_sympscan.pkl"
    )

# --------------------------------------------------
# 7. MODEL COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n\n===================================")
print("MODEL PERFORMANCE COMPARISON")
print("===================================")

print(
    results_df.to_string(index=False)
)

# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

results_df.to_csv(
    "../models/sympscan_model_results.csv",
    index=False
)

print("\nResults saved to:")
print("../models/sympscan_model_results.csv")

# --------------------------------------------------
# 9. BEST MODEL
# --------------------------------------------------

best_index = results_df["F1 Score"].idxmax()

best_model_name = results_df.loc[
    best_index,
    "Model"
]

best_f1 = results_df.loc[
    best_index,
    "F1 Score"
]

print("\n===================================")
print("BEST MODEL BY F1 SCORE")
print("===================================")

print("Model:", best_model_name)
print("F1 Score:", round(best_f1 * 100, 2), "%")

print("\n===================================")
print("TRAINING COMPLETED")
print("===================================")