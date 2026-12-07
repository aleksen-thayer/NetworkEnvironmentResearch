
import simpy
import pandas as pd
import numpy as np
import os
import argparse
import json

# ==========================================
# GENERAL CONFIGURATION
# ==========================================

NUM_SENSORS = 30
SIMULATION_TIME = 300
READING_INTERVAL = 5

PACKET_SIZE = 512 * 8
QUEUE_CAPACITY = 1000
CRITICAL_DEADLINE = 10

# Allow final packets time to meet their deadline
END_TIME = SIMULATION_TIME + CRITICAL_DEADLINE

METHODS = ["fifo", "rule_based", "ml"]

FEATURES = [
    "temperature",
    "humidity",
    "wind_speed",
    "previous_temperature",
    "temperature_change",
    "humidity_change"
]

# ==========================================
# NETWORK SCENARIOS
# ==========================================

SCENARIOS = {
    "normal": {
        "bandwidth": 64000,
        "packet_loss": 0.0,
        "min_delay": 0.1,
        "max_delay": 0.1,
        "outage_count": 0,
        "min_outage": 0,
        "max_outage": 0
    },

    "congested": {
        "bandwidth": 10000,
        "packet_loss": 0.0,
        "min_delay": 0.1,
        "max_delay": 0.1,
        "outage_count": 0,
        "min_outage": 0,
        "max_outage": 0
    },

    "unreliable": {
        "bandwidth": 64000,
        "packet_loss": 0.10,
        "min_delay": 0.1,
        "max_delay": 1.0,
        "outage_count": 3,
        "min_outage": 5,
        "max_outage": 15
    },

    "severe": {
        "bandwidth": 10000,
        "packet_loss": 0.20,
        "min_delay": 0.1,
        "max_delay": 2.0,
        "outage_count": 5,
        "min_outage": 10,
        "max_outage": 30
    }
}

# ==========================================
# LOAD OPTIMIZED RULE-BASED THRESHOLDS
# ==========================================

with open("models/rule_based_thresholds.json", "r") as file:
    RULE_THRESHOLDS = json.load(file)

# ==========================================
# OPTIMIZED RULE-BASED CLASSIFICATION
# ==========================================

def classify_rule_based(reading):

    temperature = reading["temperature"]
    humidity = reading["humidity"]
    wind_speed = reading["wind_speed"]

    critical_score = sum([
        temperature >= RULE_THRESHOLDS["critical_temperature"],
        humidity <= RULE_THRESHOLDS["critical_humidity"],
        wind_speed >= RULE_THRESHOLDS["critical_wind_speed"]
    ])

    warning_score = sum([
        temperature >= RULE_THRESHOLDS["warning_temperature"],
        humidity <= RULE_THRESHOLDS["warning_humidity"],
        wind_speed >= RULE_THRESHOLDS["warning_wind_speed"]
    ])

    if critical_score >= RULE_THRESHOLDS["critical_votes"]:
        return 2

    elif warning_score >= RULE_THRESHOLDS["warning_votes"]:
        return 1

    return 0


# ==========================================
# SCHEDULING PRIORITY
# ==========================================

def get_priority(packet, method):

    if method == "fifo":
        return 0

    elif method == "rule_based":
        return -packet["rule_based_urgency"]

    elif method == "ml":
        return -packet["predicted_urgency"]

    raise ValueError("Invalid scheduling method")


# ==========================================
# ENVIRONMENTAL TRAFFIC GENERATION
# ==========================================

def generate_traffic(data, seed):

    rng = np.random.default_rng(seed)

    readings_per_sensor = (
        SIMULATION_TIME // READING_INTERVAL
    )

    event_groups = {
        event_id: group.sort_values("reading_number")
        for event_id, group in data.groupby("event_id")
    }

    event_ids = list(event_groups.keys())

    # Each event contains 20 consecutive readings
    events_per_sensor = int(
        np.ceil(readings_per_sensor / 20)
    )

    required_events = NUM_SENSORS * events_per_sensor

    selected_events = rng.choice(
        event_ids,
        size=required_events,
        replace=False
    )

    traffic = {}

    for sensor_id in range(NUM_SENSORS):

        start = sensor_id * events_per_sensor
        end = start + events_per_sensor

        sensor_events = selected_events[start:end]

        readings = pd.concat(
            [event_groups[event] for event in sensor_events],
            ignore_index=True
        )

        traffic[sensor_id] = readings.iloc[
            :readings_per_sensor
        ].to_dict("records")

    return traffic


# ==========================================
# NETWORK OUTAGE GENERATION
# ==========================================

def generate_outages(config, seed):

    rng = np.random.default_rng(seed + 10000)

    outages = []

    count = config["outage_count"]

    if count == 0:
        return outages

    # Divide the simulation into separate windows
    # to prevent overlapping outages
    window_size = SIMULATION_TIME / count

    for i in range(count):

        duration = rng.uniform(
            config["min_outage"],
            config["max_outage"]
        )

        window_start = i * window_size
        window_end = (i + 1) * window_size

        start = rng.uniform(
            window_start,
            window_end - duration
        )

        outages.append(
            (start, start + duration)
        )

    return outages


# ==========================================
# TRANSMISSION TIME WITH OUTAGES
# ==========================================

def calculate_transmission_time(
    start_time,
    transmission_duration,
    outages
):

    current_time = start_time
    remaining = transmission_duration

    for outage_start, outage_end in outages:

        if outage_end <= current_time:
            continue

        # Wait if the network is currently offline
        if outage_start <= current_time < outage_end:
            current_time = outage_end

        # Check if transmission crosses an outage
        elif current_time + remaining > outage_start:

            available_time = outage_start - current_time

            remaining -= available_time
            current_time = outage_end

        else:
            break

    return current_time + remaining - start_time


# ==========================================
# SENSOR PROCESS
# ==========================================

def sensor(
    env,
    sensor_id,
    readings,
    queue,
    packets,
    method
):

    # Stagger packet generation
    yield env.timeout(
        sensor_id * READING_INTERVAL / NUM_SENSORS
    )

    for reading in readings:

        if env.now >= SIMULATION_TIME:
            break

        packet = {
            "packet_id": len(packets),
            "sensor_id": sensor_id,
            "event_id": int(reading["event_id"]),
            "reading_number": int(reading["reading_number"]),

            "actual_urgency": int(reading["urgency"]),

            "predicted_urgency": int(
                reading["predicted_urgency"]
            ),

            "rule_based_urgency": classify_rule_based(
                reading
            ),

            "created_at": env.now,
            "transmission_start": None,
            "delivered_at": None,
            "queue_delay": None,
            "delay": None,
            "drop_reason": None,
            "status": "pending"
        }

        packets.append(packet)

        if len(queue.items) >= QUEUE_CAPACITY:

            packet["status"] = "dropped"
            packet["drop_reason"] = "queue_full"

        else:

            priority = get_priority(packet, method)

            yield queue.put((
                priority,
                packet["packet_id"],
                packet
            ))

        yield env.timeout(READING_INTERVAL)


# ==========================================
# PACKET DELIVERY
# ==========================================

def deliver_packet(env, packet, propagation_delay):

    yield env.timeout(propagation_delay)

    packet["delivered_at"] = env.now

    packet["delay"] = (
        env.now - packet["created_at"]
    )

    packet["status"] = "delivered"

def get_outage_end(current_time, outages):

    for outage_start, outage_end in outages:

        if outage_start <= current_time < outage_end:
            return outage_end

    return None

# ==========================================
# TRANSMITTER PROCESS
# ==========================================


def transmitter(
    env,
    queue,
    config,
    outages,
    loss_values,
    delay_values
):

    while True:

        # Check whether the network is offline
        outage_end = get_outage_end(
            env.now,
            outages
        )

        if outage_end is not None:

            yield env.timeout(
                outage_end - env.now
            )

            continue

        # If no packets are available, wait briefly
        # without reserving a future packet
        if not queue.items:

            yield env.timeout(0.001)

            continue

        # Select the highest-priority available packet
        priority, packet_id, packet = yield queue.get()

        packet["transmission_start"] = env.now

        packet["queue_delay"] = (
            env.now - packet["created_at"]
        )

        base_transmission_time = (
            PACKET_SIZE / config["bandwidth"]
        )

        transmission_time = calculate_transmission_time(
            env.now,
            base_transmission_time,
            outages
        )

        yield env.timeout(transmission_time)

        # Determine whether the packet is lost
        if loss_values[packet_id] < config["packet_loss"]:

            packet["status"] = "dropped"

            packet["drop_reason"] = "network_loss"

        else:

            propagation_delay = delay_values[packet_id]

            env.process(
                deliver_packet(
                    env,
                    packet,
                    propagation_delay
                )
            )



# ==========================================
# PERFORMANCE METRICS
# ==========================================

def percentage(count, total):

    return 100 * count / total if total else 0


def calculate_metrics(results, method, scenario, seed):

    delivered = results[
        results["status"] == "delivered"
    ]

    dropped = results[
        results["status"] == "dropped"
    ]

    pending = results[
        results["status"] == "pending"
    ]

    metrics = {
        "method": method,
        "scenario": scenario,
        "seed": seed,

        "total_packets": len(results),
        "delivered_packets": len(delivered),
        "dropped_packets": len(dropped),
        "pending_packets": len(pending),

        "overall_delivery_rate": percentage(
            len(delivered), len(results)
        ),

        "average_delivery_delay": delivered["delay"].mean(),

        "average_queue_delay": delivered["queue_delay"].mean(),

        "queue_drops": (
            results["drop_reason"] == "queue_full"
        ).sum(),

        "network_drops": (
            results["drop_reason"] == "network_loss"
        ).sum()
    }

    # Evaluate each actual urgency class separately
    urgency_classes = {
        0: "normal",
        1: "warning",
        2: "critical"
    }

    for urgency, label in urgency_classes.items():

        group = results[
            results["actual_urgency"] == urgency
        ]

        group_delivered = group[
            group["status"] == "delivered"
        ]

        group_dropped = group[
            group["status"] == "dropped"
        ]

        group_pending = group[
            group["status"] == "pending"
        ]

        on_time = group_delivered[
            group_delivered["delay"] <= CRITICAL_DEADLINE
        ]

        metrics[f"{label}_total"] = len(group)

        metrics[f"{label}_delivered"] = len(
            group_delivered
        )

        metrics[f"{label}_dropped"] = len(
            group_dropped
        )

        metrics[f"{label}_pending"] = len(
            group_pending
        )

        metrics[f"{label}_delivery_rate"] = percentage(
            len(group_delivered),
            len(group)
        )

        metrics[f"{label}_on_time_count"] = len(on_time)

        metrics[f"{label}_on_time_rate"] = percentage(
            len(on_time),
            len(group)
        )

        metrics[f"{label}_average_delay"] = (
            group_delivered["delay"].mean()
        )

        metrics[f"{label}_average_queue_delay"] = (
            group_delivered["queue_delay"].mean()
        )

    return metrics


# ==========================================
# MAIN SIMULATION FUNCTION
# ==========================================

def run_simulation(method, scenario, seed=42):

    if method not in METHODS:
        raise ValueError("Invalid scheduling method")

    if scenario not in SCENARIOS:
        raise ValueError("Invalid network scenario")

    config = SCENARIOS[scenario]

    data = pd.read_csv("data/predicted_data.csv")

    traffic = generate_traffic(data, seed)

    outages = generate_outages(config, seed)

    total_packets = (
        NUM_SENSORS *
        (SIMULATION_TIME // READING_INTERVAL)
    )

    # Preassign network randomness to individual packets
    network_rng = np.random.default_rng(seed + 20000)

    loss_values = network_rng.random(total_packets)

    delay_values = network_rng.uniform(
        config["min_delay"],
        config["max_delay"],
        size=total_packets
    )

    env = simpy.Environment()

    queue = simpy.PriorityStore(
        env,
        capacity=QUEUE_CAPACITY
    )

    packets = []

    env.process(
        transmitter(
            env,
            queue,
            config,
            outages,
            loss_values,
            delay_values
        )
    )

    for sensor_id, readings in traffic.items():

        env.process(
            sensor(
                env,
                sensor_id,
                readings,
                queue,
                packets,
                method
            )
        )

    # Include events occurring exactly at the end time
    env.run(until=END_TIME + 1e-9)

    results = pd.DataFrame(packets)

    metrics = calculate_metrics(
        results,
        method,
        scenario,
        seed
    )

    metrics["outage_count"] = len(outages)

    metrics["total_outage_duration"] = sum(
        end - start for start, end in outages
    )

    return metrics, results


# ==========================================
# PRINT SIMULATION RESULTS
# ==========================================

def print_results(metrics):

    print("\n--- SIMULATION RESULTS ---")

    print("Method:", metrics["method"])
    print("Scenario:", metrics["scenario"])
    print("Seed:", metrics["seed"])

    print("\n--- NETWORK CONDITIONS ---")

    print("Number of outages:", metrics["outage_count"])

    print(
        f"Total outage duration: "
        f"{metrics['total_outage_duration']:.2f} seconds"
    )

    print("\n--- OVERALL RESULTS ---")

    print("Total packets:", metrics["total_packets"])
    print("Delivered packets:", metrics["delivered_packets"])
    print("Dropped packets:", metrics["dropped_packets"])
    print("Pending packets:", metrics["pending_packets"])

    print(
        f"Overall delivery rate: "
        f"{metrics['overall_delivery_rate']:.2f}%"
    )

    print(
        f"Average delivery delay: "
        f"{metrics['average_delivery_delay']:.3f} seconds"
    )

    print("Queue drops:", metrics["queue_drops"])
    print("Network drops:", metrics["network_drops"])

    for label in ["normal", "warning", "critical"]:

        print(f"\n--- {label.upper()} ALERT RESULTS ---")

        print("Total packets:", metrics[f"{label}_total"])

        print("Delivered:", metrics[f"{label}_delivered"])

        print("Dropped:", metrics[f"{label}_dropped"])

        print("Pending:", metrics[f"{label}_pending"])

        print(
            f"Delivery rate: "
            f"{metrics[f'{label}_delivery_rate']:.2f}%"
        )

        print(
            f"Delivered within 10 seconds: "
            f"{metrics[f'{label}_on_time_count']}"
        )

        print(
            f"On-time delivery rate: "
            f"{metrics[f'{label}_on_time_rate']:.2f}%"
        )

        print(
            f"Average delivery delay: "
            f"{metrics[f'{label}_average_delay']:.3f} seconds"
        )


# ==========================================
# COMMAND LINE EXECUTION
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--method",
        choices=METHODS,
        default="fifo"
    )

    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS.keys()),
        default="normal"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    metrics, results = run_simulation(
        args.method,
        args.scenario,
        args.seed
    )

    print_results(metrics)

    os.makedirs("results", exist_ok=True)

    filename = (
        f"results/unified_{args.method}_"
        f"{args.scenario}_{args.seed}.csv"
    )

    results.to_csv(filename, index=False)

    print("\nResults saved to:", filename)
