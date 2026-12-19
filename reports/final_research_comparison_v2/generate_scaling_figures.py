from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

SCALING = ROOT / "autoscaling_analysis"
OUTPUT = SCALING / "figures"

data = pd.read_csv(
    SCALING / "autoscaling_summary.csv"
)

EXPERIMENTS = ["Exp-19", "Exp-20", "Exp-21"]

SYSTEMS = ["System A", "System B", "System C"]

COLORS = ["#64748b", "#2563eb", "#16a34a"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})


def save(fig, filename):

    fig.text(
        0.5, 0.01,
        "System B Exp-21 uses an estimated start time.",
        ha="center", fontsize=9
    )

    fig.tight_layout(rect=(0, 0.04, 1, 1))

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


def plot_metric(column, ylabel, title, filename,
                systems=SYSTEMS, experiments=EXPERIMENTS):

    pivot = data.pivot(
        index="Experiment",
        columns="System",
        values=column
    ).reindex(
        index=experiments,
        columns=systems
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    pivot.plot(
        kind="bar",
        ax=ax,
        color=[
            COLORS[SYSTEMS.index(s)]
            for s in systems
        ],
        rot=0
    )

    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Experiment")
    ax.grid(axis="y", alpha=0.2)

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.2f",
            padding=3
        )

    ax.set_ylim(
        0, max(pivot.max().max() * 1.2, 1)
    )

    ax.legend(title="System")

    save(fig, filename)


# Figure 16 - First scale-up time.
# Exp-19 is omitted because System C did not scale.

plot_metric(
    "FirstScaleUpSeconds",
    "Elapsed time (seconds)",
    "First Scale-Up Response Time",
    "16_first_scaleup_time",
    systems=["System B", "System C"],
    experiments=["Exp-20", "Exp-21"]
)


# Figure 17 - Scaling event counts.

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, metric, title in zip(
    axes,
    ["ScaleUps", "ScaleDowns"],
    ["Scale-Up Events", "Scale-Down Events"]
):

    pivot = data.pivot(
        index="Experiment",
        columns="System",
        values=metric
    ).reindex(
        index=EXPERIMENTS,
        columns=SYSTEMS
    )

    pivot.plot(
        kind="bar",
        ax=ax,
        color=COLORS,
        rot=0
    )

    ax.set_title(title)
    ax.set_ylabel("Number of events")
    ax.set_xlabel("Experiment")
    ax.set_ylim(0, 4)
    ax.set_yticks(range(5))

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%d",
            padding=3
        )

fig.suptitle(
    "Scaling Intervention Frequency",
    fontweight="bold"
)

save(fig, "17_scaling_event_counts")


# Figure 18 - Backend capacity consumption.

plot_metric(
    "PoolInstanceSeconds",
    "Routing-pool instance-seconds",
    "Backend Capacity Consumption",
    "18_pool_instance_seconds"
)


# Figure 19 - Capacity efficiency.

plot_metric(
    "SuccessfulRequestsPerInstanceSecond",
    "Successful requests per instance-second",
    "Backend Capacity Efficiency",
    "19_backend_capacity_efficiency"
)

print("\nAll additional scaling figures generated.")
print(f"Output directory: {OUTPUT}")