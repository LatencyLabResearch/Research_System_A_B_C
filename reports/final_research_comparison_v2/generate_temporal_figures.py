from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent

TEMPORAL = ROOT / "temporal_analysis"

OUTPUT = TEMPORAL / "figures"

OUTPUT.mkdir(exist_ok=True)


performance = pd.read_csv(
    TEMPORAL / "temporal_performance.csv"
)

predictions = pd.read_csv(
    TEMPORAL / "temporal_predictions.csv"
)

scaling = pd.read_csv(
    ROOT / "autoscaling_analysis"
    / "autoscaling_timeline.csv"
)


SYSTEMS = [
    "System A",
    "System B",
    "System C"
]

COLORS = {
    "System A": "#64748b",
    "System B": "#2563eb",
    "System C": "#16a34a"
}

EXPERIMENTS = [
    ("Exp-19", "Steady traffic"),
    ("Exp-20", "Peak traffic"),
    ("Exp-21", "Burst traffic")
]


plt.rcParams.update({

    "font.family": "DejaVu Sans",

    "font.size": 11,

    "axes.spines.top": False,

    "axes.spines.right": False

})


# Retain complete 10-second windows for the figures.
# Very short final windows can produce noisy estimates.

full_performance = performance[

    performance["WindowDurationSeconds"] >= 9.999

].copy()


full_performance["WindowMidpointSeconds"] = (

    full_performance["WindowStartSeconds"] + 5

)


# Retain matching complete windows for System C.

predictions = predictions.merge(

    full_performance.loc[

        full_performance["System"] == "System C",

        ["Experiment", "WindowStartSeconds"]

    ],

    on=["Experiment", "WindowStartSeconds"],

    how="inner"

)


predictions["WindowMidpointSeconds"] = (

    predictions["WindowStartSeconds"] + 5

)


def save(fig, filename, note=None):

    if note:

        fig.text(

            0.5, 0.01,

            note,

            ha="center",

            fontsize=9

        )

    fig.tight_layout(
        rect=(0, 0.05, 1, 0.95)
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


# Figures 27-29:
# Time-aligned P95 latency and backend capacity.

for number, (experiment, label) in enumerate(

    EXPERIMENTS,

    start=27

):

    fig, axes = plt.subplots(

        2, 1,

        figsize=(12, 8),

        sharex=True,

        gridspec_kw={
            "height_ratios": [2, 1]
        }

    )

    for system in SYSTEMS:

        subset = full_performance[

            (full_performance["System"] == system) &

            (full_performance["Experiment"]
             == experiment)

        ].sort_values(
            "WindowMidpointSeconds"
        )

        system_label = system

        if (
            system == "System B"
            and experiment == "Exp-21"
        ):

            system_label += " (estimated start)"

        axes[0].plot(

            subset["WindowMidpointSeconds"],

            subset["P95LatencyMs"],

            label=system_label,

            color=COLORS[system],

            linewidth=1.8

        )

        pool = scaling[

            (scaling["System"] == system) &

            (scaling["Experiment"] == experiment)

        ].sort_values("ElapsedSeconds")

        axes[1].step(

            pool["ElapsedSeconds"],

            pool["ActivePoolInstances"],

            where="post",

            label=system_label,

            color=COLORS[system],

            linewidth=2,

            linestyle=(
                "--" if system == "System A"
                else "-"
            )

        )

    axes[0].set_title(
        "P95 Backend Latency Over Time"
    )

    axes[0].set_ylabel("Latency (ms)")

    axes[0].legend()

    axes[1].set_title(
        "Active Backend Routing Capacity"
    )

    axes[1].set_ylabel("Instances")

    axes[1].set_xlabel("Elapsed time (seconds)")

    axes[1].set_ylim(1.5, 5.5)

    axes[1].set_yticks([2, 3, 4, 5])

    for ax in axes:

        ax.grid(alpha=0.2)

    fig.suptitle(

        f"{experiment}: {label}",

        fontweight="bold"

    )

    save(

        fig,

        f"{number}_latency_scaling_{experiment.lower()}",

        note=(
            "Latency uses complete 10-second windows. "
            "System B Exp-21 uses an estimated start."
        )

    )


# Figure 30:
# Matched predicted and actual latency.

fig, axes = plt.subplots(

    1, 3,

    figsize=(18, 5.5)

)

for ax, (experiment, label) in zip(

    axes, EXPERIMENTS

):

    subset = predictions[

        predictions["Experiment"] == experiment

    ].sort_values(
        "WindowMidpointSeconds"
    )

    ax.plot(

        subset["WindowMidpointSeconds"],

        subset["MeanActualMatchedMs"],

        color="#2563eb",

        label="Actual matched latency",

        linewidth=2

    )

    ax.plot(

        subset["WindowMidpointSeconds"],

        subset["MeanPredictedMs"],

        color="#f59e0b",

        label="Predicted latency",

        linewidth=2,

        linestyle="--"

    )

    ax.set_title(f"{experiment}: {label}")

    ax.set_xlabel("Elapsed time (seconds)")

    ax.set_ylabel("Mean latency (ms)")

    ax.grid(alpha=0.2)

    ax.legend()

fig.suptitle(

    "System C: Predicted vs Actual Latency Over Time",

    fontweight="bold"

)

save(

    fig,

    "30_predicted_vs_actual_temporal",

    note=(
        "Matched requests only; grouped by backend "
        "log timestamps. Independent vertical scales."
    )

)


# Figure 31:
# Backend prediction matching rate.

fig, axes = plt.subplots(

    1, 3,

    figsize=(18, 5)

)

for ax, (experiment, label) in zip(

    axes, EXPERIMENTS

):

    subset = predictions[

        predictions["Experiment"] == experiment

    ].sort_values(
        "WindowMidpointSeconds"
    )

    ax.plot(

        subset["WindowMidpointSeconds"],

        subset["BackendMatchedPredictionPct"],

        color="#16a34a",

        linewidth=2

    )

    ax.set_title(f"{experiment}: {label}")

    ax.set_xlabel("Elapsed time (seconds)")

    ax.set_ylabel("Matched predictions (%)")

    ax.set_ylim(0, 105)

    ax.grid(alpha=0.2)

fig.suptitle(

    "System C: Backend Prediction Matching Rate",

    fontweight="bold"

)

save(

    fig,

    "31_prediction_matching_temporal",

    note=(
        "Denominator: observed backend requests "
        "within each complete 10-second window."
    )

)


# Figure 32:
# Backend request failure rate.

fig, axes = plt.subplots(

    1, 3,

    figsize=(18, 5)

)

for ax, (experiment, label) in zip(

    axes, EXPERIMENTS

):

    for system in SYSTEMS:

        subset = full_performance[

            (full_performance["System"] == system) &

            (full_performance["Experiment"]
             == experiment)

        ].sort_values(
            "WindowMidpointSeconds"
        )

        ax.plot(

            subset["WindowMidpointSeconds"],

            subset["FailureRatePct"],

            label=system,

            color=COLORS[system],

            linewidth=1.8

        )

    ax.set_title(f"{experiment}: {label}")

    ax.set_xlabel("Elapsed time (seconds)")

    ax.set_ylabel("Backend failure rate (%)")

    ax.grid(alpha=0.2)

    ax.legend()

fig.suptitle(

    "Backend Request Failure Rate Over Time",

    fontweight="bold"

)

save(

    fig,

    "32_backend_failure_temporal",

    note=(
        "Independent vertical scales. "
        "System B Exp-21 uses an estimated start."
    )

)


print("\nAll temporal figures generated.")

print(f"Output directory: {OUTPUT}")