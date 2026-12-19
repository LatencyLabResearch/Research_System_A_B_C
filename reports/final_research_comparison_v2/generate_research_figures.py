from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "figures"
OUTPUT.mkdir(exist_ok=True)

performance = pd.read_csv(
    ROOT / "master_performance_comparison.csv"
)

ml = pd.read_csv(
    ROOT / "ml_accuracy_comparison.csv"
)

decisions = pd.read_csv(
    ROOT / "decision_overhead_comparison.csv"
)

SYSTEMS = ["System A", "System B", "System C"]

COLORS = [
    "#64748b",
    "#2563eb",
    "#16a34a"
]

EXPERIMENTS = [
    ("Exp-19", "Steady traffic"),
    ("Exp-20", "Peak traffic"),
    ("Exp-21", "Burst traffic")
]

order = ["Exp-19", "Exp-20", "Exp-21"]

ml = ml.set_index("Experiment").loc[order].reset_index()

decisions = (
    decisions.set_index("Experiment")
    .loc[order]
    .reset_index()
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT / f"{filename}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {filename}")


def compare_systems(column, ylabel, title, filename):

    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5)
    )

    for ax, (experiment, label) in zip(
        axes, EXPERIMENTS
    ):

        data = (
            performance[
                performance["Experiment"] == experiment
            ]
            .set_index("System")
            .reindex(SYSTEMS)
        )

        values = data[column].astype(float)

        bars = ax.bar(
            SYSTEMS,
            values,
            color=COLORS
        )

        ax.set_title(f"{experiment}: {label}")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(values.max() * 1.22, 0.01))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

        labels = [
            f"{v:.4f}" if column == "HTTPFailureRatePct"
            else f"{v:.2f}"
            for v in values
        ]

        ax.bar_label(
            bars,
            labels=labels,
            padding=3
        )

    fig.suptitle(title + "\n(Independent Y-axis scales)", fontweight="bold")

    save_figure(fig, filename)


# 1. Mean client latency
compare_systems(
    "MeanClientLatencyMs",
    "Response time (ms)",
    "Mean Client Response Time",
    "01_mean_client_latency"
)

# 2. Client P95 latency
compare_systems(
    "P95ClientLatencyMs",
    "Response time (ms)",
    "P95 Client Response Time",
    "02_p95_client_latency"
)

# 3. Mean backend latency
compare_systems(
    "MeanBackendLatencyMs",
    "Response time (ms)",
    "Mean Backend Response Time",
    "03_mean_backend_latency"
)

# 4. Backend P99 latency
compare_systems(
    "P99BackendLatencyMs",
    "Response time (ms)",
    "P99 Backend Response Time",
    "04_p99_backend_latency"
)

# 5. Throughput
compare_systems(
    "ThroughputRPS",
    "Requests per second",
    "System Throughput Comparison",
    "05_throughput"
)

# 6. HTTP failure rate
compare_systems(
    "HTTPFailureRatePct",
    "Failed requests (%)",
    "HTTP Request Failure Rate",
    "06_http_failure_rate"
)

# 7. Maximum active backend pool size
compare_systems(
    "MaxInstances",
    "Maximum backend instances",
    "Maximum Active Backend Instances",
    "07_maximum_instances"
)


# 8. Prediction availability
fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    ml["Experiment"],
    ml["PredictionAvailabilityPct"],
    color=["#2563eb", "#f59e0b", "#16a34a"]
)

ax.set_ylim(0, 112)
ax.set_ylabel("Valid predictions (%)")
ax.set_title("Real-Time Prediction Availability")

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=4
)

save_figure(fig, "08_prediction_availability")


# 9. Prediction errors
fig, axes = plt.subplots(
    1, 2, figsize=(12, 5)
)

for ax, metric in zip(
    axes, ["MAE", "RMSE"]
):

    bars = ax.bar(
        ml["Experiment"],
        ml[metric],
        color=["#2563eb", "#f59e0b", "#16a34a"]
    )

    ax.set_ylabel("Error (ms)")
    ax.set_title(metric)
    ax.set_ylim(0, ml[metric].max() * 1.2)
    ax.bar_label(bars, fmt="%.2f", padding=3)

fig.suptitle("Online Prediction Error")

save_figure(fig, "09_prediction_errors")


# 10. R-squared
fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    ml["Experiment"],
    ml["R2"],
    color=[
        "#dc2626" if value < 0 else "#16a34a"
        for value in ml["R2"]
    ]
)

ax.axhline(0, color="black", linewidth=0.8)
ax.set_ylabel("R-squared")
ax.set_title("Online Regression Performance")
ax.bar_label(bars, fmt="%.4f", padding=3)
ax.margins(y=0.15)

save_figure(fig, "10_r_squared")


# 11. Routing policy distribution
fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    decisions["Experiment"],
    decisions["RoundRobinPct"],
    label="Round robin",
    color="#64748b"
)

ax.bar(
    decisions["Experiment"],
    decisions["LeastInflightPct"],
    bottom=decisions["RoundRobinPct"],
    label="Least inflight",
    color="#16a34a"
)

ax.set_ylim(0, 100)
ax.set_ylabel("Requests (%)")
ax.set_title("Routing Policy Distribution")
ax.legend()

save_figure(fig, "11_routing_policy")


# 12. Inference and pre-routing overhead
metrics = {
    "MeanInferenceMs": "Model inference",
    "MeanQueueWaitMs": "Queue waiting",
    "MeanRPCMs": "RPC duration",
    "MeanAllRequestsPreRouteMs": "All-request pre-routing"
}

data = (
    decisions
    .set_index("Experiment")[list(metrics)]
    .rename(columns=metrics)
    .transpose()
)

fig, ax = plt.subplots(figsize=(13, 5))

data.plot(
    kind="bar",
    ax=ax,
    color=["#2563eb", "#f59e0b", "#16a34a"],
    rot=0
)

ax.set_ylabel("Duration (ms)")
ax.set_title("Inference and Pre-Routing Overhead")
ax.legend(title="Experiment")

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", padding=3)

ax.set_ylim(0, data.max().max() * 1.2)

save_figure(fig, "12_inference_overhead")

print("\nAll research figures generated.")
print(f"Output directory: {OUTPUT}")
