
import pandas as pd
import joblib
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load prepared datasets
train_data = pd.read_csv("data/training_data.csv")
test_data = pd.read_csv("data/testing_data.csv")

FEATURES = [
    "temperature",
    "humidity",
    "wind_speed",
    "previous_temperature",
    "temperature_change",
    "humidity_change"
]

TARGET = "urgency"

# Separate features and target labels
X_train = train_data[FEATURES]
y_train = train_data[TARGET]

X_test = test_data[FEATURES]
y_test = test_data[TARGET]

# Initialize Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# Train the model
print("Training Random Forest model...")
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
print("\n--- MODEL PERFORMANCE ---")

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1, 2],
    target_names=["Normal", "Warning", "Critical"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1, 2]))

# Display feature importance
importance = pd.DataFrame({
    "Feature": FEATURES,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n--- FEATURE IMPORTANCE ---")
print(importance.to_string(index=False))

# Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/random_forest_model.pkl")

print("\nModel saved successfully!")
