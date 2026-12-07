
import os
import time
import pandas as pd
import numpy as np

from network_simulation import (
    run_simulation,
    METHODS,
    SCENARIOS,
    NUM_SENSORS,
    SIMULATION_TIME,
    READING_INTERVAL
)

# ==========================================
# EXPERIMENT CONFIGURATION
# ==========================================

NUM_REPETITIONS = 30
START_SEED = 100

SEEDS = list(range(
    START_SEED,
    START_SEED + NUM_REPETITIONS
))

EXPECTED_PACKETS = (
    NUM_SENSORS *
    (SIMULATION_TIME // READING_INTERVAL)
)

TOTAL_RUNS = (
    len(METHODS)
    * len(SCENARIOS)
    * NUM_REPETITIONS
)

RESULTS_DIR = "results/experiments"
PACKET_DIR = f"{RESULTS_DIR}/packets"

METRICS_FILE = (
    f"{RESULTS_DIR}/experiment_results.csv"
)

INPUT_COLUMNS = [
    "packet_id",
    "sensor_id",
    "event_id",
    "reading_number",
    "actual_urgency",
    "predicted_urgency",
    "rule_based_urgency",
    "created_at"
]

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PACKET_DIR, exist_ok=True)

# ==========================================
# LOAD EXISTING RESULTS
# ==========================================

all_metrics = []

if os.path.exists(METRICS_FILE):

    existing = pd.read_csv(METRICS_FILE)

    all_metrics = existing.to_dict("records")

completed_runs = {
    (
        row["scenario"],
        row["method"],
        int(row["seed"])
    )
    for row in all_metrics
}

initial_completed = len(completed_runs)

# ==========================================
# DISPLAY EXPERIMENT CONFIGURATION
# ==========================================

print("\n--- EXPERIMENT CONFIGURATION ---")

print("Methods:", METHODS)
print("Scenarios:", list(SCENARIOS.keys()))
print("Repetitions:", NUM_REPETITIONS)
print("Seeds:", SEEDS)
print("Total simulations:", TOTAL_RUNS)
print("Packets per simulation:", EXPECTED_PACKETS)

print(
    "Previously completed:",
    initial_completed
)

start_time = time.perf_counter()

# ==========================================
# RUN ALL EXPERIMENTS
# ==========================================

for scenario in SCENARIOS:

    print(f"\n--- SCENARIO: {scenario.upper()} ---")

    for seed in SEEDS:

        reference_traffic = None
        reference_outage_duration = None

        for method in METHODS:

            run_key = (
                scenario,
                method,
                seed
            )

            packet_filename = (
                f"{PACKET_DIR}/"
                f"{scenario}_{method}_{seed}.csv"
            )

            # Resume completed simulations
            if run_key in completed_runs:

                if not os.path.exists(packet_filename):
                    raise FileNotFoundError(
                        packet_filename
                    )

                packets = pd.read_csv(
                    packet_filename
                )

                metrics = next(
                    row for row in all_metrics
                    if (
                        row["scenario"],
                        row["method"],
                        int(row["seed"])
                    ) == run_key
                )

                already_completed = True

            else:

                metrics, packets = run_simulation(
                    method,
                    scenario,
                    seed
                )

                already_completed = False

            # ==================================
            # VALIDATE PACKET ACCOUNTING
            # ==================================

            assert len(packets) == EXPECTED_PACKETS

            assert packets["packet_id"].is_unique

            assert (
                metrics["delivered_packets"]
                + metrics["dropped_packets"]
                + metrics["pending_packets"]
                == EXPECTED_PACKETS
            )

            assert (
                metrics["queue_drops"]
                + metrics["network_drops"]
                == metrics["dropped_packets"]
            )

            for label in [
                "normal",
                "warning",
                "critical"
            ]:

                assert (
                    metrics[f"{label}_delivered"]
                    + metrics[f"{label}_dropped"]
                    + metrics[f"{label}_pending"]
                    == metrics[f"{label}_total"]
                )

                assert (
                    metrics[f"{label}_on_time_count"]
                    <= metrics[f"{label}_delivered"]
                )

            # ==================================
            # VERIFY IDENTICAL TRAFFIC
            # ==================================

            current_traffic = (
                packets[INPUT_COLUMNS]
                .sort_values("packet_id")
                .reset_index(drop=True)
            )

            if reference_traffic is None:

                reference_traffic = (
                    current_traffic.copy()
                )

            else:

                pd.testing.assert_frame_equal(
                    reference_traffic,
                    current_traffic,
                    check_exact=False,
                    rtol=1e-10,
                    atol=1e-10
                )

            # ==================================
            # VERIFY OUTAGE CONDITIONS
            # ==================================

            if reference_outage_duration is None:

                reference_outage_duration = (
                    metrics["total_outage_duration"]
                )

            else:

                assert np.isclose(
                    reference_outage_duration,
                    metrics["total_outage_duration"]
                )

            assert (
                metrics["outage_count"]
                == SCENARIOS[scenario]["outage_count"]
            )

            # ==================================
            # SAVE NEW RESULTS
            # ==================================

            if already_completed:
                continue

            packets.to_csv(
                packet_filename,
                index=False
            )

            all_metrics.append(metrics)

            completed_runs.add(run_key)

            # Checkpoint results after every run
            results_df = pd.DataFrame(all_metrics)

            temporary_file = (
                METRICS_FILE + ".tmp"
            )

            results_df.to_csv(
                temporary_file,
                index=False
            )

            os.replace(
                temporary_file,
                METRICS_FILE
            )

            # ==================================
            # DISPLAY PROGRESS
            # ==================================

            completed = len(completed_runs)

            new_runs = (
                completed - initial_completed
            )

            elapsed = (
                time.perf_counter() - start_time
            )

            average_runtime = elapsed / new_runs

            remaining = (
                TOTAL_RUNS - completed
            )

            estimated_remaining = (
                average_runtime * remaining
            )

            progress = (
                completed / TOTAL_RUNS * 100
            )

            print(
                f"[{completed}/{TOTAL_RUNS}] "
                f"{progress:.1f}% | "
                f"{scenario} | "
                f"{method} | "
                f"seed={seed} | "
                f"Critical on-time: "
                f"{metrics['critical_on_time_rate']:.2f}% | "
                f"ETA: "
                f"{estimated_remaining / 60:.1f} min"
            )

# ==========================================
# FINAL RESULTS
# ==========================================

results_df = pd.DataFrame(all_metrics)

results_df = results_df.sort_values([
    "scenario",
    "seed",
    "method"
])

assert len(results_df) == TOTAL_RUNS

assert not results_df.duplicated(
    subset=["scenario", "method", "seed"]
).any()

group_counts = results_df.groupby([
    "scenario",
    "method"
]).size()

assert len(group_counts) == (
    len(SCENARIOS) * len(METHODS)
)

assert (
    group_counts == NUM_REPETITIONS
).all()

results_df.to_csv(
    METRICS_FILE,
    index=False
)

elapsed = time.perf_counter() - start_time

# ==========================================
# PRELIMINARY SUMMARY
# ==========================================

summary_columns = [
    "overall_delivery_rate",
    "critical_delivery_rate",
    "critical_on_time_rate",
    "critical_average_delay",
    "normal_delivery_rate",
    "warning_delivery_rate"
]

summary = (
    results_df
    .groupby(["scenario", "method"])[summary_columns]
    .mean()
    .reset_index()
)

summary.to_csv(
    f"{RESULTS_DIR}/preliminary_summary.csv",
    index=False
)

print("\n--- EXPERIMENTS COMPLETE ---")

print("Total simulations:", len(results_df))

print(
    "Total simulated packets:",
    results_df["total_packets"].sum()
)

print(
    f"Execution time: "
    f"{elapsed / 60:.2f} minutes"
)

print("\n--- RUNS PER CONFIGURATION ---")
print(group_counts.to_string())

print("\n--- PRELIMINARY AVERAGE RESULTS ---")

print(
    summary.round(3).to_string(index=False)
)

print("\nResults saved to:", RESULTS_DIR)
