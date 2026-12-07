
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from network_simulation import classify_rule_based

# Load training data
df = pd.read_csv("data/training_data.csv")

FEATURES = [
    "temperature",
    "humidity",
    "wind_speed",
    "previous_temperature",
    "temperature_change",
    "humidity_change"
]

LABELS = ["Normal", "Warning", "Critical"]

# Actual urgency labels
y_true = df["urgency"]

# ==========================================
# RULE-BASED CLASSIFICATION
# ==========================================

df["rule_based_prediction"] = df.apply(
    classify_rule_based,
    axis=1
)

y_rule = df["rule_based_prediction"]

print("\n--- RULE-BASED CLASSIFIER ---")

print(f"Accuracy: {accuracy_score(y_true, y_rule):.4f}")

print("\nClassification Report:")

print(classification_report(
    y_true,
    y_rule,
    labels=[0, 1, 2],
    target_names=LABELS,
    zero_division=0
))

print("\nConfusion Matrix:")

print(confusion_matrix(
    y_true,
    y_rule,
    labels=[0, 1, 2]
))

print("\nPredicted urgency distribution:")

print(y_rule.value_counts().sort_index())

# ==========================================
# MACHINE LEARNING CLASSIFICATION
# ==========================================

model = joblib.load(
    "models/random_forest_model.pkl"
)

y_ml = model.predict(df[FEATURES])

print("\n--- ML CLASSIFIER (TRAINING DATA) ---")

print(f"Accuracy: {accuracy_score(y_true, y_ml):.4f}")

print("\nClassification Report:")

print(classification_report(
    y_true,
    y_ml,
    labels=[0, 1, 2],
    target_names=LABELS,
    zero_division=0
))

print("\nConfusion Matrix:")

print(confusion_matrix(
    y_true,
    y_ml,
    labels=[0, 1, 2]
))

# ==========================================
# ENVIRONMENTAL CONDITIONS BY URGENCY
# ==========================================

print("\n--- AVERAGE CONDITIONS BY URGENCY ---")

print(
    df.groupby("urgency")[FEATURES]
    .mean()
    .round(3)
    .to_string()
)

print("\n--- MEDIAN CONDITIONS BY URGENCY ---")

print(
    df.groupby("urgency")[FEATURES]
    .median()
    .round(3)
    .to_string()
)

print("\n--- RULE-BASED CRITICAL ALERT ANALYSIS ---")

critical = df[df["urgency"] == 2]

correct_critical = critical[
    critical["rule_based_prediction"] == 2
]

missed_critical = critical[
    critical["rule_based_prediction"] != 2
]

print("Total actual critical alerts:", len(critical))

print("Correctly identified:", len(correct_critical))

print("Missed critical alerts:", len(missed_critical))

print("\nSample missed critical alerts:")

print(
    missed_critical[
        FEATURES + ["rule_based_prediction"]
    ].head(10).to_string(index=False)
)
