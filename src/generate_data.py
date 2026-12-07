
import numpy as np
import pandas as pd
import os

# Dataset configuration
NUM_EVENTS = 1000
READINGS_PER_EVENT = 20
NUM_SENSORS = 30

np.random.seed(42)


def generate_environmental_event(event_id):
    """Generate a sequence of synthetic environmental readings."""

    sensor_id = np.random.randint(1, NUM_SENSORS + 1)

    # Each event receives an underlying environmental risk profile.
    # This creates a range of conditions across the simulated events.
    event_risk = np.random.beta(2, 2.8)

    # Starting environmental conditions
    temperature = 18 + (28 * event_risk) + np.random.normal(0, 3)
    humidity = 78 - (58 * event_risk) + np.random.normal(0, 6)
    wind_speed = 5 + (30 * event_risk) + np.random.normal(0, 4)

    # Environmental trends vary with the event's risk profile
    temperature_trend = -0.1 + (0.9 * event_risk)
    humidity_trend = 0.2 - (1.1 * event_risk)
    wind_trend = np.random.normal(0.1, 0.25)

    readings = []

    for reading_number in range(READINGS_PER_EVENT):

        previous_temperature = temperature
        previous_humidity = humidity

        # Update environmental conditions over time
        temperature += temperature_trend + np.random.normal(0, 0.7)
        humidity += humidity_trend + np.random.normal(0, 1.5)
        wind_speed += wind_trend + np.random.normal(0, 1.5)

        # Keep values within reasonable simulation ranges
        temperature = np.clip(temperature, -10, 60)
        humidity = np.clip(humidity, 0, 100)
        wind_speed = np.clip(wind_speed, 0, 100)

        # Calculate changes between readings
        temperature_change = temperature - previous_temperature
        humidity_change = humidity - previous_humidity

        # Normalize environmental measurements
        heat_factor = np.clip((temperature - 20) / 30, 0, 1)
        dryness_factor = np.clip((75 - humidity) / 65, 0, 1)
        wind_factor = np.clip(wind_speed / 40, 0, 1)

        temperature_trend_factor = np.clip(
            temperature_change / 2, 0, 1
        )

        humidity_trend_factor = np.clip(
            -humidity_change / 3, 0, 1
        )

        # Combine multiple environmental factors into a risk score
        risk_score = (
            0.28 * heat_factor
            + 0.24 * dryness_factor
            + 0.18 * wind_factor
            + 0.17 * temperature_trend_factor
            + 0.13 * humidity_trend_factor
        )

        # Add controlled uncertainty to the simulated risk assessment
        risk_score += np.random.normal(0, 0.035)

        # Assign urgency based on the combined risk score
        if risk_score >= 0.45:
            urgency = 2
        elif risk_score >= 0.28:
            urgency = 1
        else:
            urgency = 0

        readings.append({
            "event_id": event_id,
            "sensor_id": sensor_id,
            "reading_number": reading_number,
            "temperature": temperature,
            "humidity": humidity,
            "wind_speed": wind_speed,
            "previous_temperature": previous_temperature,
            "temperature_change": temperature_change,
            "humidity_change": humidity_change,
            "urgency": urgency
        })

    return readings


def main():

    all_readings = []

    # Generate all environmental events
    for event_id in range(NUM_EVENTS):
        event_readings = generate_environmental_event(event_id)
        all_readings.extend(event_readings)

    # Convert readings into a DataFrame
    df = pd.DataFrame(all_readings)

    # Create data directory if necessary
    os.makedirs("data", exist_ok=True)

    # Save dataset
    output_path = "data/environmental_data.csv"
    df.to_csv(output_path, index=False)

    # Display dataset information
    print("Dataset generated successfully!")
    print("Total readings:", len(df))

    print("\nUrgency distribution:")
    print(df["urgency"].value_counts().sort_index())

    print("\nUrgency percentages:")
    print(
        (df["urgency"].value_counts(normalize=True)
         .sort_index() * 100).round(2)
    )

    print("\nDataset preview:")
    print(df.head())

    print("\nDataset saved to", output_path)


if __name__ == "__main__":
    main()
