
import os
import pandas as pd
import numpy as np

from scipy import stats
from itertools import combinations

# ==========================================
# CONFIGURATION
# ==========================================

INPUT_FILE = (
    "results/experiments/experiment_results.csv"
)

OUTPUT_DIR = "results/analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)

CONFIDENCE_LEVEL = 0.95
ALPHA = 0.05

SCENARIOS = [
    "normal",
    "congested",
    "unreliable",
    "severe"
]

METHODS = [
    "fifo",
    "rule_based",
    "ml"
]

METRICS = [
    "overall_delivery_rate",
    "average_delivery_delay",
    "average_queue_delay",
    "critical_delivery_rate",
    "critical_on_time_rate",
    "critical_average_delay",
    "critical_average_queue_delay",
    "normal_delivery_rate",
    "warning_delivery_rate"
]

PRIMARY_METRIC = "critical_on_time_rate"

# ==========================================
# LOAD EXPERIMENTAL RESULTS
# ==========================================

df = pd.read_csv(INPUT_FILE)

assert len(df) == 360

assert not df.duplicated(
    subset=["scenario", "method", "seed"]
).any()

assert (
    df.groupby(["scenario", "method"]).size()
    == 30
).all()

print("\n--- EXPERIMENT DATA LOADED ---")

print("Total simulations:", len(df))

print(
    "Total packet instances:",
    df["total_packets"].sum()
)

# ==========================================
# CONFIDENCE INTERVAL FUNCTION
# ==========================================

def confidence_interval(values):

    values = np.asarray(values, dtype=float)

    values = values[np.isfinite(values)]

    n = len(values)

    if n == 0:
        return np.nan, np.nan

    mean = np.mean(values)

    if n == 1:
        return np.nan, np.nan

    sd = np.std(values, ddof=1)

    if np.isclose(sd, 0, atol=1e-10):
        return mean, mean

    standard_error = sd / np.sqrt(n)

    margin = stats.t.ppf(
        (1 + CONFIDENCE_LEVEL) / 2,
        df=n - 1
    ) * standard_error

    return mean - margin, mean + margin


# ==========================================
# DESCRIPTIVE STATISTICS
# ==========================================

summary_rows = []

for scenario in SCENARIOS:

    for method in METHODS:

        group = df[
            (df["scenario"] == scenario)
            & (df["method"] == method)
        ]

        for metric in METRICS:

            values = (
                group[metric]
                .dropna()
                .to_numpy(dtype=float)
            )

            n = len(values)

            lower, upper = confidence_interval(
                values
            )

            summary_rows.append({

                "scenario": scenario,
                "method": method,
                "metric": metric,

                "n": n,

                "mean": (
                    np.mean(values)
                    if n else np.nan
                ),

                "std": (
                    np.std(values, ddof=1)
                    if n > 1 else np.nan
                ),

                "median": (
                    np.median(values)
                    if n else np.nan
                ),

                "minimum": (
                    np.min(values)
                    if n else np.nan
                ),

                "maximum": (
                    np.max(values)
                    if n else np.nan
                ),

                "ci_lower": lower,
                "ci_upper": upper
            })

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    f"{OUTPUT_DIR}/descriptive_statistics.csv",
    index=False
)

# ==========================================
# PAIRED STATISTICAL TESTS
# ==========================================

comparison_rows = []

for scenario in SCENARIOS:

    scenario_data = df[
        df["scenario"] == scenario
    ]

    for metric in METRICS:

        paired = scenario_data.pivot(
            index="seed",
            columns="method",
            values=metric
        )

        for baseline, comparison in combinations(
            METHODS, 2
        ):

            pair = paired[
                [baseline, comparison]
            ].dropna()

            baseline_values = (
                pair[baseline].to_numpy()
            )

            comparison_values = (
                pair[comparison].to_numpy()
            )

            # Positive differences indicate
            # higher values for comparison method

            differences = (
                comparison_values
                - baseline_values
            )

            n = len(differences)

            if n < 2:
                continue

            mean_difference = np.mean(
                differences
            )

            sd_difference = np.std(
                differences,
                ddof=1
            )

            lower, upper = confidence_interval(
                differences
            )

            # Handle identical outcomes
            if np.allclose(
                differences,
                0,
                rtol=0,
                atol=1e-10
            ):

                t_statistic = 0.0
                p_value = 1.0
                cohens_dz = 0.0

            elif np.isclose(
                sd_difference,
                0,
                atol=1e-10
            ):

                # No meaningful variance estimate
                t_statistic = np.nan
                p_value = np.nan
                cohens_dz = np.nan

            else:

                test = stats.ttest_rel(
                    comparison_values,
                    baseline_values
                )

                t_statistic = test.statistic

                p_value = test.pvalue

                cohens_dz = (
                    mean_difference
                    / sd_difference
                )

            baseline_mean = np.mean(
                baseline_values
            )

            comparison_mean = np.mean(
                comparison_values
            )

            if not np.isclose(
                baseline_mean, 0
            ):

                percent_change = (
                    mean_difference
                    / baseline_mean
                    * 100
                )

            else:

                percent_change = np.nan

            comparison_rows.append({

                "scenario": scenario,
                "metric": metric,

                "baseline": baseline,
                "comparison": comparison,

                "n_pairs": n,

                "baseline_mean": baseline_mean,
                "comparison_mean": comparison_mean,

                "mean_difference": mean_difference,
                "percent_change": percent_change,

                "difference_ci_lower": lower,
                "difference_ci_upper": upper,

                "t_statistic": t_statistic,
                "p_value": p_value,

                "cohens_dz": cohens_dz
            })

comparisons = pd.DataFrame(
    comparison_rows
)

# ==========================================
# HOLM MULTIPLE COMPARISON CORRECTION
# ==========================================

def holm_correction(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    adjusted = np.full(
        len(p_values),
        np.nan
    )

    valid_indices = np.where(
        np.isfinite(p_values)
    )[0]

    ordered = valid_indices[
        np.argsort(
            p_values[valid_indices]
        )
    ]

    m = len(ordered)

    running_maximum = 0.0

    for rank, index in enumerate(ordered):

        corrected = (
            (m - rank) * p_values[index]
        )

        running_maximum = max(
            running_maximum,
            corrected
        )

        adjusted[index] = min(
            running_maximum,
            1.0
        )

    return adjusted


# Primary outcome:
# 4 scenarios x 3 method comparisons
# = 12 primary comparisons

comparisons["adjusted_p_value"] = np.nan

primary_mask = (
    comparisons["metric"]
    == PRIMARY_METRIC
)

comparisons.loc[
    primary_mask,
    "adjusted_p_value"
] = holm_correction(
    comparisons.loc[
        primary_mask,
        "p_value"
    ].to_numpy()
)

# Secondary outcomes are exploratory.
# Apply correction across all secondary tests.

secondary_mask = ~primary_mask

comparisons.loc[
    secondary_mask,
    "adjusted_p_value"
] = holm_correction(
    comparisons.loc[
        secondary_mask,
        "p_value"
    ].to_numpy()
)

comparisons["significant"] = np.where(
    comparisons["adjusted_p_value"].isna(),
    "not_testable",
    np.where(
        comparisons["adjusted_p_value"] < ALPHA,
        "yes",
        "no"
    )
)

comparisons.to_csv(
    f"{OUTPUT_DIR}/paired_comparisons.csv",
    index=False
)

# ==========================================
# ML IMPROVEMENTS OVER BASELINES
# ==========================================

improvements = comparisons[
    comparisons["comparison"] == "ml"
].copy()

# For delays, smaller values are better.
# For delivery rates, larger values are better.

improvements["improvement_percent"] = (
    improvements["percent_change"]
)

delay_mask = improvements[
    "metric"
].str.contains("delay")

improvements.loc[
    delay_mask,
    "improvement_percent"
] *= -1

improvements.to_csv(
    f"{OUTPUT_DIR}/ml_improvements.csv",
    index=False
)

# ==========================================
# DISPLAY PRIMARY RESULTS
# ==========================================

print("\n--- PRIMARY OUTCOME STATISTICS ---")

primary_summary = summary[
    summary["metric"] == PRIMARY_METRIC
]

print(
    primary_summary[[
        "scenario",
        "method",
        "n",
        "mean",
        "std",
        "ci_lower",
        "ci_upper"
    ]]
    .round(4)
    .to_string(index=False)
)

# ==========================================
# DISPLAY PRIMARY PAIRED COMPARISONS
# ==========================================

print("\n--- PRIMARY PAIRED COMPARISONS ---")

primary_comparisons = comparisons[
    comparisons["metric"] == PRIMARY_METRIC
]

print(
    primary_comparisons[[
        "scenario",
        "baseline",
        "comparison",
        "mean_difference",
        "difference_ci_lower",
        "difference_ci_upper",
        "adjusted_p_value",
        "cohens_dz",
        "significant"
    ]]
    .round(6)
    .to_string(index=False)
)

# ==========================================
# DISPLAY CRITICAL DELAY RESULTS
# ==========================================

print("\n--- CRITICAL DELAY STATISTICS ---")

delay_summary = summary[
    summary["metric"]
    == "critical_average_delay"
]

print(
    delay_summary[[
        "scenario",
        "method",
        "mean",
        "std",
        "ci_lower",
        "ci_upper"
    ]]
    .round(4)
    .to_string(index=False)
)

# ==========================================
# DISPLAY ML IMPROVEMENTS
# ==========================================

print("\n--- ML IMPROVEMENTS ---")

important_metrics = [
    "critical_delivery_rate",
    "critical_on_time_rate",
    "critical_average_delay"
]

important_improvements = improvements[
    improvements["metric"].isin(
        important_metrics
    )
]

print(
    important_improvements[[
        "scenario",
        "metric",
        "baseline",
        "baseline_mean",
        "comparison_mean",
        "mean_difference",
        "improvement_percent",
        "adjusted_p_value",
        "significant"
    ]]
    .round(4)
    .to_string(index=False)
)

# ==========================================
# FINISH
# ==========================================

print("\n--- ANALYSIS COMPLETE ---")

print(
    "Descriptive statistics:",
    f"{OUTPUT_DIR}/descriptive_statistics.csv"
)

print(
    "Paired comparisons:",
    f"{OUTPUT_DIR}/paired_comparisons.csv"
)

print(
    "ML improvements:",
    f"{OUTPUT_DIR}/ml_improvements.csv"
)
