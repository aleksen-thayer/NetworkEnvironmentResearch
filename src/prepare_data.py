
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Load dataset
df = pd.read_csv("data/environmental_data.csv")

# Features the model is allowed to use
FEATURES = [
    "temperature",
    "humidity",
    "wind_speed",
    "previous_temperature",
    "temperature_change",
    "humidity_change"
]

# Target the model will learn to predict
TARGET = "urgency"

# Keep all readings from the same event in one split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(df[FEATURES], df[TARGET], groups=df["event_id"])
)

# Create training and testing datasets
train_data = df.iloc[train_indices]
test_data = df.iloc[test_indices]

X_train = train_data[FEATURES]
y_train = train_data[TARGET]

X_test = test_data[FEATURES]
y_test = test_data[TARGET]

# Verify that no events appear in both datasets
train_events = set(train_data["event_id"])
test_events = set(test_data["event_id"])

print("Training readings:", len(X_train))
print("Testing readings:", len(X_test))

print("\nTraining events:", len(train_events))
print("Testing events:", len(test_events))

print("\nEvents shared between training and testing:",
      len(train_events.intersection(test_events)))

print("\nTraining urgency distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting urgency distribution:")
print(y_test.value_counts().sort_index())

# Save the prepared datasets
train_data.to_csv("data/training_data.csv", index=False)
test_data.to_csv("data/testing_data.csv", index=False)

print("\nPrepared datasets saved successfully!")
