
import pandas as pd
import numpy as np
import json

from itertools import product

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# LOAD TRAINING DATA
# ==========================================

df = pd.read_csv("data/training_data.csv")

temperature = df["temperature"].to_numpy()
humidity = df["humidity"].to_numpy()
wind_speed = df["wind_speed"].to_numpy()

y_true = df["urgency"].to_numpy(dtype=int)

# ==========================================
# CANDIDATE THRESHOLDS
# ==========================================

warning_temperatures = [27, 29, 31, 33]
warning_humidities = [50, 55, 60, 65]
warning_wind_speeds = [12, 15, 18, 21]

critical_temperatures = [34, 37, 40, 43]
critical_humidities = [30, 35, 40, 45, 50]
critical_wind_speeds = [20, 23, 26, 29]

warning_votes = [1, 2, 3]
critical_votes = [1, 2, 3]

# ==========================================
# PRECOMPUTE WARNING CONDITIONS
# ==========================================

warning_candidates = []

for temp, hum, wind, votes in product(
    warning_temperatures,
    warning_humidities,
    warning_wind_speeds,
    warning_votes
):

    score = (
        (temperature >= temp).astype(int)
        + (humidity <= hum).astype(int)
        + (wind_speed >= wind).astype(int)
    )

    warning_candidates.append({
        "temperature": temp,
        "humidity": hum,
        "wind_speed": wind,
        "votes": votes,
        "mask": score >= votes
    })

# ==========================================
# PRECOMPUTE CRITICAL CONDITIONS
# ==========================================

critical_candidates = []

for temp, hum, wind, votes in product(
    critical_temperatures,
    critical_humidities,
    critical_wind_speeds,
    critical_votes
):

    score = (
        (temperature >= temp).astype(int)
        + (humidity <= hum).astype(int)
        + (wind_speed >= wind).astype(int)
    )

    critical_candidates.append({
        "temperature": temp,
        "humidity": hum,
        "wind_speed": wind,
        "votes": votes,
        "mask": score >= votes
    })

# ==========================================
# GRID SEARCH
# ==========================================

best_score = -1
best_parameters = None
best_predictions = None

evaluated = 0

print("Starting rule-based optimization...")

for critical in critical_candidates:

    for warning in warning_candidates:

        # Ensure critical thresholds are stricter
        if critical["temperature"] < warning["temperature"]:
            continue

        if critical["humidity"] > warning["humidity"]:
            continue

        if critical["wind_speed"] < warning["wind_speed"]:
            continue

        if critical["votes"] < warning["votes"]:
            continue

        predictions = np.where(
            critical["mask"],
            2,
            np.where(warning["mask"], 1, 0)
        )

        # Fast confusion matrix calculation
        matrix = np.bincount(
            3 * y_true + predictions,
            minlength=9
        ).reshape(3, 3)

        true_positive = np.diag(matrix)

        actual_counts = matrix.sum(axis=1)
        predicted_counts = matrix.sum(axis=0)

        denominator = actual_counts + predicted_counts

        f1_scores = np.divide(
            2 * true_positive,
            denominator,
            out=np.zeros(3, dtype=float),
            where=denominator != 0
        )

        macro_f1 = f1_scores.mean()

        evaluated += 1

        if macro_f1 > best_score:

            best_score = macro_f1

            best_predictions = predictions.copy()

            best_parameters = {
                "warning_temperature": warning["temperature"],
                "warning_humidity": warning["humidity"],
                "warning_wind_speed": warning["wind_speed"],
                "warning_votes": warning["votes"],

                "critical_temperature": critical["temperature"],
                "critical_humidity": critical["humidity"],
                "critical_wind_speed": critical["wind_speed"],
                "critical_votes": critical["votes"]
            }

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n--- OPTIMIZATION RESULTS ---")

print("Combinations evaluated:", evaluated)

print(f"Best macro F1-score: {best_score:.4f}")

print("\nBest threshold parameters:")

for key, value in best_parameters.items():
    print(f"{key}: {value}")

print("\n--- OPTIMIZED RULE-BASED CLASSIFIER ---")

print(
    f"Accuracy: "
    f"{accuracy_score(y_true, best_predictions):.4f}"
)

print("\nClassification Report:")

print(classification_report(
    y_true,
    best_predictions,
    labels=[0, 1, 2],
    target_names=["Normal", "Warning", "Critical"],
    zero_division=0
))

print("\nConfusion Matrix:")

print(confusion_matrix(
    y_true,
    best_predictions,
    labels=[0, 1, 2]
))

print("\nPredicted urgency distribution:")

print(
    pd.Series(best_predictions)
    .value_counts()
    .sort_index()
)

# ==========================================
# SAVE OPTIMIZED THRESHOLDS
# ==========================================

with open(
    "models/rule_based_thresholds.json",
    "w"
) as file:

    json.dump(
        best_parameters,
        file,
        indent=4
    )

print("\nOptimized thresholds saved to:")
print("models/rule_based_thresholds.json")
