
# General simulation settings

NUM_SENSORS = 30
PACKET_SIZE_BYTES = 512
SIMULATION_DURATION = 300
SENSOR_READING_INTERVAL = 5

CRITICAL_ALERT_DEADLINE = 10
NUM_REPETITIONS = 30

# Network scenarios

NETWORK_SCENARIOS = {
    "normal": {
        "bandwidth": 100000,
        "packet_loss": 0.00,
        "latency": 0.05,
        "outage_probability": 0.00,
        "outage_duration": 0
    },

    "congested": {
        "bandwidth": 10000,
        "packet_loss": 0.01,
        "latency": 0.10,
        "outage_probability": 0.00,
        "outage_duration": 0
    },

    "unreliable": {
        "bandwidth": 50000,
        "packet_loss": 0.15,
        "latency": 0.25,
        "outage_probability": 0.05,
        "outage_duration": 5
    },

    "severe": {
        "bandwidth": 5000,
        "packet_loss": 0.30,
        "latency": 0.50,
        "outage_probability": 0.10,
        "outage_duration": 15
    }
}
