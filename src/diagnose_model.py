
import pandas as pd
import joblib

# Load test data and trained model
df = pd.read_csv("data/testing_data.csv")
model = joblib.load("models/random_forest_model.pkl")

FEATURES = [
    "temperature",
    "humidity",
    "wind_speed",
    "previous_temperature",
    "temperature_change",
    "humidity_change"
]

X_test = df[FEATURES]

# Generate model predictions
df["predicted_urgency"] = model.predict(X_test)

# Recreate the original labeling rules
def threshold_rule(row):
    if (
        row["temperature"] >= 45
        and row["humidity"] <= 20
        and row["wind_speed"] >= 15
    ):
        return 2
    elif row["temperature"] >= 35 and row["humidity"] <= 35:
        return 1
    else:
        return 0

df["rule_urgency"] = df.apply(threshold_rule, axis=1)

# Compare predictions
print("\n--- MODEL VS ORIGINAL RULES ---")
print(
    "Matching predictions:",
    (df["predicted_urgency"] == df["rule_urgency"]).sum(),
    "out of",
    len(df)
)

# Inspect prediction confidence
probabilities = model.predict_proba(X_test)

df["prediction_confidence"] = probabilities.max(axis=1)

print("\n--- PREDICTION CONFIDENCE ---")
print(df["prediction_confidence"].describe())

# Show critical predictions
print("\n--- CRITICAL READINGS ---")
print(
    df[df["predicted_urgency"] == 2][
        ["temperature", "humidity", "wind_speed",
         "urgency", "predicted_urgency", "prediction_confidence"]
    ].head(20)
)
