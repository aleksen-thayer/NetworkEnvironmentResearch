
import pandas as pd
import numpy as np

from network_simulation import (
    run_simulation,
    METHODS,
    SCENARIOS,
    NUM_SENSORS,
    SIMULATION_TIME,
    READING_INTERVAL,
    CRITICAL_DEADLINE,
    END_TIME
)

SEED = 42

EXPECTED_PACKETS = (
    NUM_SENSORS *
    (SIMULATION_TIME // READING_INTERVAL)
)

URGENCY_CLASSES = [
    "normal",
    "warning",
    "critical"
]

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

validation_results = []

reference_traffic = None

# ==========================================
# VALIDATE ALL METHODS AND SCENARIOS
# ==========================================

for scenario in SCENARIOS:

    reference_outage_duration = None

    for method in METHODS:

        print(
            f"\nValidating {method} "
            f"under {scenario} conditions..."
        )

        metrics, packets = run_simulation(
            method,
            scenario,
            SEED
        )

        # ==================================
        # CHECK 1: TOTAL PACKET COUNT
        # ==================================

        assert len(packets) == EXPECTED_PACKETS

        assert packets["packet_id"].is_unique

        # ==================================
        # CHECK 2: PACKET ACCOUNTING
        # ==================================

        assert (
            metrics["delivered_packets"]
            + metrics["dropped_packets"]
            + metrics["pending_packets"]
            == metrics["total_packets"]
        )

        assert (
            metrics["queue_drops"]
            + metrics["network_drops"]
            == metrics["dropped_packets"]
        )

        # ==================================
        # CHECK 3: URGENCY ACCOUNTING
        # ==================================

        assert sum(
            metrics[f"{label}_total"]
            for label in URGENCY_CLASSES
        ) == EXPECTED_PACKETS

        for label in URGENCY_CLASSES:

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
        # CHECK 4: VALID DELIVERY TIMES
        # ==================================

        delivered = packets[
            packets["status"] == "delivered"
        ]

        assert (delivered["delay"] >= 0).all()

        assert (
            delivered["queue_delay"] >= 0
        ).all()

        assert (
            delivered["delivered_at"]
            >= delivered["transmission_start"]
        ).all()

        assert (
            delivered["delivered_at"]
            <= END_TIME + 1e-8
        ).all()

        assert np.allclose(
            delivered["delay"],
            delivered["delivered_at"]
            - delivered["created_at"]
        )

        # ==================================
        # CHECK 5: CRITICAL DEADLINE
        # ==================================

        critical_on_time = delivered[
            (delivered["actual_urgency"] == 2)
            & (delivered["delay"] <= CRITICAL_DEADLINE)
        ]

        assert (
            len(critical_on_time)
            == metrics["critical_on_time_count"]
        )

        # ==================================
        # CHECK 6: IDENTICAL INPUT TRAFFIC
        # ==================================

        current_traffic = (
            packets[INPUT_COLUMNS]
            .sort_values("packet_id")
            .reset_index(drop=True)
        )

        if reference_traffic is None:

            reference_traffic = current_traffic.copy()

        else:

            pd.testing.assert_frame_equal(
                reference_traffic,
                current_traffic
            )

        # ==================================
        # CHECK 7: MATCHING OUTAGE CONDITIONS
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
        # CHECK 8: NORMAL NETWORK PERFORMANCE
        # ==================================

        if scenario == "normal":

            assert (
                metrics["delivered_packets"]
                == EXPECTED_PACKETS
            )

            assert metrics["dropped_packets"] == 0

            assert metrics["pending_packets"] == 0

            assert (
                metrics["critical_on_time_rate"]
                == 100
            )

        print("PASS: All validation checks")

        validation_results.append(metrics)

# ==========================================
# SAVE VALIDATION RESULTS
# ==========================================

df = pd.DataFrame(validation_results)

columns = [
    "scenario",
    "method",
    "total_packets",
    "overall_delivery_rate",
    "critical_delivery_rate",
    "critical_on_time_rate",
    "critical_average_delay"
]

print("\n--- VALIDATION SUMMARY ---")

print(
    df[columns]
    .round(3)
    .to_string(index=False)
)

df.to_csv(
    "results/validation_results.csv",
    index=False
)

print("\nAll 12 simulations passed validation!")

print(
    "Validation results saved to "
    "results/validation_results.csv"
)
