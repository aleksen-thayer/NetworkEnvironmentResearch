
import pandas as pd
import joblib

# Load saved model
model = joblib.load("models/random_forest_model.pkl")

# Load unseen testing data
df = pd.read_csv("data/testing_data.csv")

FEATURES = [
    "temperature",
    "humidity",
    "wind_speed",
    "previous_temperature",
    "temperature_change",
    "humidity_change"
]

# Generate urgency predictions
df["predicted_urgency"] = model.predict(df[FEATURES])

# Generate prediction confidence scores
probabilities = model.predict_proba(df[FEATURES])

df["prediction_confidence"] = probabilities.max(axis=1)

# Convert numeric urgency into readable labels
urgency_labels = {
    0: "Normal",
    1: "Warning",
    2: "Critical"
}

df["actual_label"] = df["urgency"].map(urgency_labels)

df["predicted_label"] = df["predicted_urgency"].map(
    urgency_labels
)

# Check whether each prediction was correct
df["correct_prediction"] = (
    df["urgency"] == df["predicted_urgency"]
)

# Display results
print("\n--- SAMPLE MODEL PREDICTIONS ---")

columns = [
    "temperature",
    "humidity",
    "wind_speed",
    "actual_label",
    "predicted_label",
    "prediction_confidence"
]

print(df[columns].head(15).to_string(index=False))

# Prediction summary
print("\n--- PREDICTION SUMMARY ---")

print("Total predictions:", len(df))

print("Correct predictions:",
      df["correct_prediction"].sum())

print("Incorrect predictions:",
      (~df["correct_prediction"]).sum())

print("Average prediction confidence:",
      df["prediction_confidence"].mean())

# Display critical predictions
print("\n--- SAMPLE CRITICAL ALERTS ---")

critical = df[df["urgency"] == 2]

print(critical[columns].head(10).to_string(index=False))

# Display misclassified critical alerts
print("\n--- MISCLASSIFIED CRITICAL ALERTS ---")

missed_critical = df[
    (df["urgency"] == 2) &
    (df["predicted_urgency"] != 2)
]

print(missed_critical[columns].head(10).to_string(index=False))

print("\nTotal misclassified critical alerts:",
      len(missed_critical))

# Save predictions for analysis
df.to_csv("data/predicted_data.csv", index=False)

print("\nPredictions saved successfully!")
