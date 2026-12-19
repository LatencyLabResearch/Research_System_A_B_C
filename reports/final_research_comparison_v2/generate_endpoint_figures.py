from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent

REPORT = ROOT / "endpoint_analysis"

OUTPUT = REPORT / "figures"
OUTPUT.mkdir(exist_ok=True)


endpoints = pd.read_csv(
    REPORT / "endpoint_performance_comparison.csv"
)

groups = pd.read_csv(
    REPORT / "complexity_group_comparison.csv"
)


SYSTEMS = [
    "System A",
    "System B",
    "System C"
]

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

ENDPOINT_ORDER = [
    "L1", "L2", "M1", "M2", "H1", "H2"
]

GROUP_ORDER = [
    "Lightweight",
    "Medium",
    "Heavyweight"
]


plt.rcParams.update({

    "font.family": "DejaVu Sans",

    "font.size": 10,

    "axes.titlesize": 12,

    "axes.spines.top": False,

    "axes.spines.right": False

})


def save(fig, filename):

    fig.text(

        0.5, 0.01,

        "Backend middleware measurements; "
        "independent vertical-axis scales.",

        ha="center",

        fontsize=9

    )

    fig.tight_layout(
        rect=(0, 0.04, 1, 0.92)
    )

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


def compare(data, index, order, metric,
            ylabel, title, filename):

    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 5.5)
    )

    for ax, (experiment, label) in zip(
        axes, EXPERIMENTS
    ):

        subset = data[
            data["Experiment"] == experiment
        ]

        pivot = (
            subset
            .pivot(
                index=index,
                columns="System",
                values=metric
            )
            .reindex(
                index=order,
                columns=SYSTEMS
            )
        )

        pivot.plot(

            kind="bar",

            ax=ax,

            color=COLORS,

            rot=0,

            width=0.8,

            legend=False

        )

        ax.set_title(
            f"{experiment}: {label}"
        )

        ax.set_ylabel(ylabel)

        ax.set_xlabel("")

        ax.grid(axis="y", alpha=0.2)

        ax.set_axisbelow(True)

        maximum = pivot.max().max()

        ax.set_ylim(
            0,
            max(maximum * 1.15, 0.01)
        )

        # Add labels to complexity-group charts.
        # Endpoint charts contain more bars,
        # so numerical values remain in the CSV.

        if index == "ComplexityGroup":

            for container in ax.containers:

                ax.bar_label(

                    container,

                    fmt="%.1f",

                    padding=2,

                    fontsize=8

                )

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(

        handles,

        labels,

        loc="upper center",

        bbox_to_anchor=(0.5, 0.93),

        ncol=3

    )

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold"
    )

    save(fig, filename)


# Figure 20

compare(

    endpoints,

    "EndpointCode",

    ENDPOINT_ORDER,

    "MeanLatencyMs",

    "Response time (ms)",

    "Mean Backend Latency by Endpoint",

    "20_endpoint_mean_latency"

)


# Figure 21

compare(

    endpoints,

    "EndpointCode",

    ENDPOINT_ORDER,

    "P95LatencyMs",

    "Response time (ms)",

    "P95 Backend Latency by Endpoint",

    "21_endpoint_p95_latency"

)


# Figure 22

compare(

    endpoints,

    "EndpointCode",

    ENDPOINT_ORDER,

    "P99LatencyMs",

    "Response time (ms)",

    "P99 Backend Latency by Endpoint",

    "22_endpoint_p99_latency"

)


# Figure 23

compare(

    endpoints,

    "EndpointCode",

    ENDPOINT_ORDER,

    "FailureRatePct",

    "Failed backend requests (%)",

    "Backend Failure Rate by Endpoint",

    "23_endpoint_failure_rate"

)


# Figure 24

compare(

    groups,

    "ComplexityGroup",

    GROUP_ORDER,

    "MeanLatencyMs",

    "Response time (ms)",

    "Mean Backend Latency by Complexity",

    "24_complexity_mean_latency"

)


# Figure 25

compare(

    groups,

    "ComplexityGroup",

    GROUP_ORDER,

    "P95LatencyMs",

    "Response time (ms)",

    "P95 Backend Latency by Complexity",

    "25_complexity_p95_latency"

)


# Figure 26

compare(

    groups,

    "ComplexityGroup",

    GROUP_ORDER,

    "SuccessfulMeanLatencyMs",

    "Response time (ms)",

    "Successful-Request Mean Latency by Complexity",

    "26_complexity_successful_latency"

)


print("\nAll endpoint figures generated.")

print(f"Output directory: {OUTPUT}")