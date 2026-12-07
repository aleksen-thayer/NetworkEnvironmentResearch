
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
    precision_score
)

from network_simulation import classify_rule_based

# ==========================================
# LOAD HELD-OUT TEST DATA
# ==========================================

df = pd.read_csv("data/predicted_data.csv")

LABELS = ["Normal", "Warning", "Critical"]

y_true = df["urgency"]

# ==========================================
# GENERATE RULE-BASED PREDICTIONS
# ==========================================

df["rule_based_urgency"] = df.apply(
    classify_rule_based,
    axis=1
)

y_rule = df["rule_based_urgency"]

# Previously generated Random Forest predictions
y_ml = df["predicted_urgency"]

# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate_classifier(name, predictions):

    print(f"\n--- {name.upper()} ---")

    print(
        f"Accuracy: "
        f"{accuracy_score(y_true, predictions):.4f}"
    )

    print("\nClassification Report:")

    print(classification_report(
        y_true,
        predictions,
        labels=[0, 1, 2],
        target_names=LABELS,
        zero_division=0
    ))

    print("\nConfusion Matrix:")

    print(confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1, 2]
    ))

    print("\nPredicted urgency distribution:")

    print(predictions.value_counts().sort_index())

    critical_true = y_true == 2
    critical_predicted = predictions == 2

    return {
        "classifier": name,

        "accuracy": accuracy_score(
            y_true, predictions
        ),

        "macro_f1": f1_score(
            y_true,
            predictions,
            average="macro"
        ),

        "critical_precision": precision_score(
            critical_true,
            critical_predicted,
            zero_division=0
        ),

        "critical_recall": recall_score(
            critical_true,
            critical_predicted,
            zero_division=0
        ),

        "critical_f1": f1_score(
            critical_true,
            critical_predicted,
            zero_division=0
        ),

        "critical_correct": (
            critical_true & critical_predicted
        ).sum(),

        "critical_missed": (
            critical_true & ~critical_predicted
        ).sum(),

        "critical_as_normal": (
            critical_true & (predictions == 0)
        ).sum(),

        "false_critical_alerts": (
            ~critical_true & critical_predicted
        ).sum()
    }


# ==========================================
# COMPARE CLASSIFIERS
# ==========================================

rule_metrics = evaluate_classifier(
    "Optimized Rule-Based",
    y_rule
)

ml_metrics = evaluate_classifier(
    "Random Forest",
    y_ml
)

comparison = pd.DataFrame([
    rule_metrics,
    ml_metrics
])

print("\n--- CLASSIFIER COMPARISON ---")

print(
    comparison.set_index("classifier")
    .transpose()
    .round(4)
    .to_string()
)

# ==========================================
# SAVE RESULTS
# ==========================================

comparison.to_csv(
    "results/classifier_comparison.csv",
    index=False
)

df.to_csv(
    "results/classifier_predictions.csv",
    index=False
)

print("\nClassifier comparison saved successfully!")
