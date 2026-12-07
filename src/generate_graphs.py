
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.ticker import PercentFormatter
from sklearn.metrics import confusion_matrix

# ==========================================
# CONFIGURATION
# ==========================================

OUTPUT_DIR = "results/graphs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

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

METHOD_LABELS = {
    "fifo": "FIFO",
    "rule_based": "Rule-Based",
    "ml": "ML-Based"
}

COLORS = {
    "fifo": "#7F8C8D",
    "rule_based": "#E69F00",
    "ml": "#0072B2"
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 10,
    "figure.dpi": 150
})

# ==========================================
# LOAD RESULTS
# ==========================================

experiments = pd.read_csv(
    "results/experiments/experiment_results.csv"
)

statistics = pd.read_csv(
    "results/analysis/descriptive_statistics.csv"
)

comparisons = pd.read_csv(
    "results/analysis/paired_comparisons.csv"
)

classifiers = pd.read_csv(
    "results/classifier_comparison.csv"
)

predictions = pd.read_csv(
    "results/classifier_predictions.csv"
)

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        f"{OUTPUT_DIR}/{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        f"{OUTPUT_DIR}/{filename}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {filename}")


def format_axis(ax):

    ax.grid(
        axis="y",
        alpha=0.25,
        linestyle="--"
    )

    ax.set_axisbelow(True)


def grouped_metric(
    metric,
    title,
    ylabel,
    filename,
    percentage=False
):

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(SCENARIOS))

    width = 0.25

    for i, method in enumerate(METHODS):

        subset = statistics[
            (statistics["metric"] == metric)
            & (statistics["method"] == method)
        ]

        subset = (
            subset.set_index("scenario")
            .loc[SCENARIOS]
        )

        means = subset["mean"].to_numpy()

        lower_errors = np.maximum(
            means - subset["ci_lower"].to_numpy(),
            0
        )

        upper_errors = np.maximum(
            subset["ci_upper"].to_numpy() - means,
            0
        )

        bars = ax.bar(
            x + (i - 1) * width,
            means,
            width,
            label=METHOD_LABELS[method],
            color=COLORS[method],
            yerr=[lower_errors, upper_errors],
            capsize=4,
            edgecolor="white"
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=5,
            fontsize=8
        )

    ax.set_title(title, pad=15)

    ax.set_ylabel(ylabel)

    ax.set_xlabel("Network Scenario")

    ax.set_xticks(x)

    ax.set_xticklabels([
        scenario.capitalize()
        for scenario in SCENARIOS
    ])

    if percentage:

        ax.set_ylim(0, 115)

        ax.yaxis.set_major_formatter(
            PercentFormatter(xmax=100)
        )

    else:

        ax.margins(y=0.18)

    ax.legend(loc="upper center", ncol=3)

    format_axis(ax)

    save_figure(fig, filename)


# ==========================================
# FIGURE 1: CLASSIFIER PERFORMANCE
# ==========================================

metrics = [
    "accuracy",
    "macro_f1",
    "critical_precision",
    "critical_recall",
    "critical_f1"
]

metric_labels = [
    "Accuracy",
    "Macro F1",
    "Critical\nPrecision",
    "Critical\nRecall",
    "Critical\nF1"
]

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(metrics))

width = 0.35

classifier_names = [
    "Optimized Rule-Based",
    "Random Forest"
]

classifier_colors = [
    COLORS["rule_based"],
    COLORS["ml"]
]

for i, name in enumerate(classifier_names):

    row = classifiers[
        classifiers["classifier"] == name
    ].iloc[0]

    values = [
        row[metric] * 100
        for metric in metrics
    ]

    bars = ax.bar(
        x + (i - 0.5) * width,
        values,
        width,
        label=name,
        color=classifier_colors[i]
    )

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=4,
        fontsize=9
    )

ax.set_title(
    "Environmental Urgency Classification Performance"
)

ax.set_ylabel("Performance")

ax.set_xticks(x)

ax.set_xticklabels(metric_labels)

ax.set_ylim(0, 115)

ax.yaxis.set_major_formatter(
    PercentFormatter(xmax=100)
)

ax.legend(loc="upper center", ncol=2)

format_axis(ax)

save_figure(
    fig,
    "figure_01_classifier_performance"
)


# ==========================================
# FIGURE 2: CONFUSION MATRICES
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

prediction_columns = [
    "rule_based_urgency",
    "predicted_urgency"
]

labels = [
    "Normal",
    "Warning",
    "Critical"
]

for ax, column, name in zip(
    axes,
    prediction_columns,
    classifier_names
):

    matrix = confusion_matrix(
        predictions["urgency"],
        predictions[column],
        labels=[0, 1, 2]
    )

    normalized = (
        matrix
        / matrix.sum(axis=1, keepdims=True)
        * 100
    )

    ax.imshow(
        normalized,
        cmap="Blues",
        vmin=0,
        vmax=100
    )

    for i in range(3):

        for j in range(3):

            color = (
                "white"
                if normalized[i, j] > 50
                else "black"
            )

            ax.text(
                j,
                i,
                f"{matrix[i, j]}\n"
                f"({normalized[i, j]:.1f}%)",
                ha="center",
                va="center",
                color=color
            )

    ax.set_title(name)

    ax.set_xticks(range(3))
    ax.set_yticks(range(3))

    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    ax.set_xlabel("Predicted Urgency")
    ax.set_ylabel("Actual Urgency")

fig.suptitle(
    "Environmental Urgency Classification Confusion Matrices"
)

save_figure(
    fig,
    "figure_02_confusion_matrices"
)


# ==========================================
# FIGURE 3: CRITICAL ON-TIME DELIVERY
# ==========================================

grouped_metric(
    "critical_on_time_rate",
    "Critical Alert On-Time Delivery Rate",
    "Critical Alerts Delivered Within 10 Seconds",
    "figure_03_critical_on_time",
    percentage=True
)


# ==========================================
# FIGURE 4: CRITICAL DELIVERY RATE
# ==========================================

grouped_metric(
    "critical_delivery_rate",
    "Critical Alert Delivery Rate",
    "Critical Alert Delivery Rate",
    "figure_04_critical_delivery",
    percentage=True
)


# ==========================================
# FIGURE 5: CRITICAL DELIVERY LATENCY
# ==========================================

grouped_metric(
    "critical_average_delay",
    "Average Critical Alert Delivery Latency",
    "Delivery Delay (seconds)",
    "figure_05_critical_latency"
)


# ==========================================
# FIGURE 6: PAIRED ML IMPROVEMENTS
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

subset = comparisons[
    (comparisons["metric"] == "critical_on_time_rate")
    & (comparisons["comparison"] == "ml")
]

y = np.arange(len(SCENARIOS))

baselines = ["fifo", "rule_based"]

for i, baseline in enumerate(baselines):

    group = subset[
        subset["baseline"] == baseline
    ].set_index("scenario").loc[SCENARIOS]

    means = group["mean_difference"].to_numpy()

    lower = np.maximum(
        means - group["difference_ci_lower"].to_numpy(),
        0
    )

    upper = np.maximum(
        group["difference_ci_upper"].to_numpy() - means,
        0
    )

    ax.errorbar(
        means,
        y + (i - 0.5) * 0.22,
        xerr=[lower, upper],
        fmt="o",
        capsize=5,
        color=COLORS[baseline],
        label=f"ML vs. {METHOD_LABELS[baseline]}"
    )

ax.axvline(
    0,
    color="black",
    linestyle="--",
    linewidth=1
)

ax.set_yticks(y)

ax.set_yticklabels([
    scenario.capitalize()
    for scenario in SCENARIOS
])

ax.invert_yaxis()

ax.set_xlabel(
    "On-Time Delivery Improvement (percentage points)"
)

ax.set_title(
    "Paired ML Improvements with 95% Confidence Intervals"
)

ax.legend()

ax.grid(axis="x", alpha=0.25)

save_figure(
    fig,
    "figure_06_paired_ml_improvements"
)


# ==========================================
# FIGURE 7: DELIVERY RATE BY URGENCY
# ==========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 9),
    sharey=True
)

urgency_metrics = [
    "normal_delivery_rate",
    "warning_delivery_rate",
    "critical_delivery_rate"
]

x = np.arange(3)

width = 0.25

for ax, scenario in zip(
    axes.flat,
    SCENARIOS
):

    for i, method in enumerate(METHODS):

        group = statistics[
            (statistics["scenario"] == scenario)
            & (statistics["method"] == method)
        ].set_index("metric")

        values = group.loc[
            urgency_metrics,
            "mean"
        ].to_numpy()

        ax.bar(
            x + (i - 1) * width,
            values,
            width,
            color=COLORS[method],
            label=METHOD_LABELS[method]
        )

    ax.set_title(scenario.capitalize())

    ax.set_xticks(x)

    ax.set_xticklabels([
        "Normal",
        "Warning",
        "Critical"
    ])

    ax.set_ylim(0, 110)

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=100)
    )

    ax.set_ylabel("Delivery Rate")

    format_axis(ax)

handles, legend_labels = (
    axes.flat[0].get_legend_handles_labels()
)

fig.legend(
    handles,
    legend_labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.95),
    ncol=3
)

fig.suptitle(
    "Packet Delivery Rates by Actual Urgency",
    y=0.99
)

fig.subplots_adjust(top=0.86)

save_figure(
    fig,
    "figure_07_delivery_by_urgency"
)


# ==========================================
# FIGURE 8: LATENCY DISTRIBUTIONS
# ==========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 9)
)

for ax, scenario in zip(
    axes.flat,
    SCENARIOS
):

    values = []

    for method in METHODS:

        group = experiments[
            (experiments["scenario"] == scenario)
            & (experiments["method"] == method)
        ]

        values.append(
            group["critical_average_delay"]
            .dropna()
            .to_numpy()
        )

    boxes = ax.boxplot(
        values,
        patch_artist=True,
        widths=0.5
    )

    for box, method in zip(
        boxes["boxes"],
        METHODS
    ):

        box.set_facecolor(COLORS[method])

        box.set_alpha(0.75)

    ax.set_xticks([1, 2, 3])

    ax.set_xticklabels([
        METHOD_LABELS[method]
        for method in METHODS
    ])

    ax.set_title(scenario.capitalize())

    ax.set_ylabel(
        "Run-Level Mean Critical Delay (seconds)"
    )

    format_axis(ax)

fig.suptitle(
    "Distribution of Mean Critical Delivery Latency Across 30 Runs"
)

save_figure(
    fig,
    "figure_08_latency_distributions"
)


# ==========================================
# FIGURE 9: OVERALL DELIVERY RATE
# ==========================================

grouped_metric(
    "overall_delivery_rate",
    "Overall Network Packet Delivery Rate",
    "Overall Packet Delivery Rate",
    "figure_09_overall_delivery",
    percentage=True
)


# ==========================================
# FIGURE 10: CRITICAL PACKET OUTCOMES
# ==========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 9),
    sharey=True
)

outcome_colors = {
    "On Time": "#009E73",
    "Late": "#E69F00",
    "Dropped": "#D55E00",
    "Pending": "#999999"
}

for ax, scenario in zip(
    axes.flat,
    SCENARIOS
):

    outcome_rows = []

    for method in METHODS:

        group = experiments[
            (experiments["scenario"] == scenario)
            & (experiments["method"] == method)
        ]

        total = group["critical_total"]

        outcome_rows.append({

            "On Time": (
                group["critical_on_time_count"]
                / total * 100
            ).mean(),

            "Late": (
                (
                    group["critical_delivered"]
                    - group["critical_on_time_count"]
                )
                / total * 100
            ).mean(),

            "Dropped": (
                group["critical_dropped"]
                / total * 100
            ).mean(),

            "Pending": (
                group["critical_pending"]
                / total * 100
            ).mean()
        })

    outcomes = pd.DataFrame(outcome_rows)

    bottom = np.zeros(len(METHODS))

    for outcome, color in outcome_colors.items():

        values = outcomes[outcome].to_numpy()

        ax.bar(
            range(len(METHODS)),
            values,
            bottom=bottom,
            color=color,
            label=outcome
        )

        bottom += values

    ax.set_title(scenario.capitalize())

    ax.set_xticks(range(len(METHODS)))

    ax.set_xticklabels([
        METHOD_LABELS[method]
        for method in METHODS
    ])

    ax.set_ylim(0, 100)

    ax.set_ylabel("Critical Packet Outcomes")

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=100)
    )

handles, legend_labels = (
    axes.flat[0].get_legend_handles_labels()
)

fig.legend(
    handles,
    legend_labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.95),
    ncol=4
)

fig.suptitle(
    "Critical Packet Outcomes by Scheduling Method",
    y=0.99
)

fig.subplots_adjust(top=0.86)

save_figure(
    fig,
    "figure_10_critical_packet_outcomes"
)

# ==========================================
# FINISH
# ==========================================

print("\n--- GRAPH GENERATION COMPLETE ---")

print("Total figures: 10")

print("Output formats: PNG and PDF")

print("PNG resolution: 300 DPI")

print("Graphs saved to:", OUTPUT_DIR)
