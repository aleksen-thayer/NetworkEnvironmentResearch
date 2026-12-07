
import pandas as pd
import matplotlib.pyplot as plt

# Load the generated dataset
df = pd.read_csv("data/environmental_data.csv")

# Basic dataset information
print("\n--- DATASET INFORMATION ---")
print(df.info())

# Check for missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Summary statistics
print("\n--- SUMMARY STATISTICS ---")
print(df.describe())

# Urgency distribution
print("\n--- URGENCY COUNTS ---")
print(df["urgency"].value_counts().sort_index())

# Plot urgency distribution
df["urgency"].value_counts().sort_index().plot(
    kind="bar",
    title="Distribution of Environmental Alert Urgency",
    xlabel="Urgency Level",
    ylabel="Number of Readings"
)

plt.xticks([0, 1, 2], ["Normal", "Warning", "Critical"], rotation=0)
plt.tight_layout()
plt.show()

# Plot temperature distribution by urgency
df.boxplot(column="temperature", by="urgency")
plt.title("Temperature by Urgency Level")
plt.suptitle("")
plt.xlabel("Urgency Level")
plt.ylabel("Temperature")
plt.tight_layout()
plt.show()
