
import simpy
import pandas as pd
import numpy as np

# -----------------------------
# SIMULATION CONFIGURATION
# -----------------------------

SCENARIO = "congested"

NUM_SENSORS = 30
SIMULATION_TIME = 300
READING_INTERVAL = 5

PACKET_SIZE = 512 * 8  # Bits
QUEUE_CAPACITY = 1000
PROPAGATION_DELAY = 0.1
CRITICAL_DEADLINE = 10

RANDOM_SEED = 42

SCENARIOS = {
    "normal": {
        "bandwidth": 64000,
        "packet_loss": 0.0
    },
    "congested": {
        "bandwidth": 10000,
        "packet_loss": 0.0
    }
}

config = SCENARIOS[SCENARIO]

BANDWIDTH = config["bandwidth"]
PACKET_LOSS = config["packet_loss"]

# Load held-out environmental data
data = pd.read_csv("data/predicted_data.csv")

# Separate random generators
traffic_rng = np.random.default_rng(RANDOM_SEED)
network_rng = np.random.default_rng(RANDOM_SEED + 1)

# Track simulation results
packets = []

def classify_rule_based(reading):

    temperature = reading["temperature"]
    humidity = reading["humidity"]
    wind_speed = reading["wind_speed"]

    if (
        temperature >= 45
        and humidity <= 20
        and wind_speed >= 15
    ):
        return 2

    elif temperature >= 35 and humidity <= 35:
        return 1

    else:
        return 0

# -----------------------------
# SENSOR PACKET GENERATION
# -----------------------------

def sensor(env, sensor_id, queue, readings):

    # Stagger sensor transmission times
    yield env.timeout(sensor_id * READING_INTERVAL / NUM_SENSORS)

    for reading in readings:

        if env.now >= SIMULATION_TIME:
            break

        packet = {
            "packet_id": len(packets),
            "sensor_id": sensor_id,
            "actual_urgency": int(reading["urgency"]),
            "predicted_urgency": int(reading["predicted_urgency"]),
            "rule_based_urgency": classify_rule_based(reading),
            "created_at": env.now,
            "transmission_start": None,
            "delivered_at": None,
            "delay": None,
            "status": "pending"
        }

        packets.append(packet)

        # Drop packet if the queue is full
        if len(queue.items) >= QUEUE_CAPACITY:
            packet["status"] = "dropped"

        else:
            priority = -packet["rule_based_urgency"]

            yield queue.put((
                priority,
                packet["packet_id"],
                packet
            ))

        yield env.timeout(READING_INTERVAL)


# -----------------------------
# PACKET TRANSMISSION
# -----------------------------

def deliver_packet(env, packet):

    yield env.timeout(PROPAGATION_DELAY)

    packet["delivered_at"] = env.now
    packet["delay"] = (
        env.now - packet["created_at"]
    )
    packet["status"] = "delivered"


def transmitter(env, queue):

    while True:

        # Retrieve oldest packet
        priority, packet_id, packet = yield queue.get()

        packet["transmission_start"] = env.now

        # Calculate transmission delay
        transmission_delay = PACKET_SIZE / BANDWIDTH

        yield env.timeout(transmission_delay)

        # Simulate packet loss
        if network_rng.random() < PACKET_LOSS:
            packet["status"] = "dropped"
        else:
            env.process(deliver_packet(env, packet))


# -----------------------------
# RUN SIMULATION
# -----------------------------

env = simpy.Environment()

queue = simpy.PriorityStore(
    env,
    capacity=QUEUE_CAPACITY
)

env.process(transmitter(env, queue))

# Generate identical traffic for repeatable experiments
readings_per_sensor = SIMULATION_TIME // READING_INTERVAL

total_readings = NUM_SENSORS * readings_per_sensor

sample_indices = traffic_rng.choice(
    len(data),
    size=total_readings,
    replace=False
)

sampled_data = data.iloc[sample_indices]

for sensor_id in range(NUM_SENSORS):

    start = sensor_id * readings_per_sensor
    end = start + readings_per_sensor

    readings = sampled_data.iloc[start:end].to_dict("records")

    env.process(
        sensor(env, sensor_id, queue, readings)
    )

env.run(until=SIMULATION_TIME)

# -----------------------------
# ANALYZE RESULTS
# -----------------------------

results = pd.DataFrame(packets)

delivered = results[
    results["status"] == "delivered"
]

dropped = results[
    results["status"] == "dropped"
]

pending = results[
    results["status"] == "pending"
]

critical = results[
    results["actual_urgency"] == 2
]

critical_delivered = critical[
    critical["status"] == "delivered"
]

critical_on_time = critical_delivered[
    critical_delivered["delay"] <= CRITICAL_DEADLINE
]

def percentage(count, total):
    return 100 * count / total if total else 0

print("\n--- RULE-BASED SIMULATION RESULTS ---")

print("Scenario:", SCENARIO)
print("Total packets:", len(results))
print("Delivered packets:", len(delivered))
print("Dropped packets:", len(dropped))
print("Pending packets:", len(pending))

print(
    f"Overall delivery rate: "
    f"{percentage(len(delivered), len(results)):.2f}%"
)

print(
    f"Average delivery delay: "
    f"{delivered['delay'].mean():.3f} seconds"
)

print("\n--- CRITICAL ALERT RESULTS ---")

print("Total critical packets:", len(critical))

print(
    "Critical packets delivered:",
    len(critical_delivered)
)

print(
    "Critical packets delivered on time:",
    len(critical_on_time)
)

print(
    f"Critical delivery rate: "
    f"{percentage(len(critical_delivered), len(critical)):.2f}%"
)

print(
    f"Critical on-time delivery rate: "
    f"{percentage(len(critical_on_time), len(critical)):.2f}%"
)

print(
    f"Average critical delivery delay: "
    f"{critical_delivered['delay'].mean():.3f} seconds"
)

# Save packet-level results
results.to_csv(
    f"results/rule_based_{SCENARIO}.csv",
    index=False
)

print("\nSimulation results saved successfully!")
