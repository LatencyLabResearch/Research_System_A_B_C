from pathlib import Path
from datetime import datetime
import json
import re

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent

OUTPUT = ROOT / "autoscaling_analysis"
OUTPUT.mkdir(exist_ok=True)

FIGURES = OUTPUT / "figures"
FIGURES.mkdir(exist_ok=True)

manifest = pd.read_csv(
    ROOT / "experiment_manifest.csv"
)

summaries = []
timeline_rows = []


def parse_time(value):
    return datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )


def read_events(system, directory):

    events = []

    path = directory / "autoscaler_logs.txt"

    lines = path.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    for line in lines:

        if system == "System B":

            match = re.search(
                r"\[([^\]]+Z)\].*?pool -> (.+)",
                line
            )

            if not match:
                continue

            timestamp = parse_time(match.group(1))

            instances = re.findall(
                r"\binstance[1-5]\b",
                match.group(2)
            )

            events.append(
                (timestamp, len(set(instances)))
            )

        elif system == "System C":

            start = line.find("{")

            if start < 0:
                continue

            record = json.loads(line[start:])

            if record.get("event") not in (
                "scale_up", "scale_down"
            ):
                continue

            events.append((
                parse_time(record["ts"]),
                int(record["after"])
            ))

    return sorted(events), lines


for _, experiment in manifest.iterrows():

    system = experiment["System"]
    experiment_id = experiment["Experiment"]

    directory = Path(experiment["Directory"])

    print(f"Analysing {system} - {experiment_id}")

    k6 = json.loads(
        (directory / "k6_summary.json")
        .read_text(encoding="utf-8-sig")
    )

    requests = int(
        k6["metrics"]["http_reqs"]["count"]
    )

    request_rate = float(
        k6["metrics"]["http_reqs"]["rate"]
    )

    duration = requests / request_rate

    failure_rate = float(
        k6["metrics"]["http_req_failed"]["value"]
    )

    successful = requests - round(
        requests * failure_rate
    )

    initial = 3 if system == "System A" else 2

    events = []

    timing_source = "Recorded k6 start"

    if system == "System A":

        timing_source = "Static capacity; start not required"

    else:

        raw_events, lines = read_events(
            system, directory
        )

        timing_path = directory / "experiment_timing.json"

        if timing_path.exists():

            timing = json.loads(
                timing_path.read_text(
                    encoding="utf-8-sig"
                )
            )

            start_time = parse_time(
                timing["StartTimeUTC"]
            )

        else:

            if (system, experiment_id) != (
                "System B", "Exp-21"
            ):
                raise ValueError(
                    f"Unexpected missing timing: {directory}"
                )

            # Approximate start for System B Exp-21.
            start_time = parse_time(
                "2026-12-19T03:25:17.382Z"
            )

            timing_source = (
                "Estimated from first autoscaler log"
            )

        for timestamp, count in raw_events:

            elapsed = (
                timestamp - start_time
            ).total_seconds()

            if not 2 <= count <= 5:
                raise ValueError(
                    f"Invalid pool size: {count}"
                )

            if 0 <= elapsed <= duration:

                events.append((elapsed, count))

            elif elapsed < 0:

                initial = count

    current = initial
    previous_time = 0.0

    instance_seconds = 0.0

    scale_ups = 0
    scale_downs = 0

    maximum = initial
    first_scale_up = None

    points = [(0.0, initial)]

    for elapsed, count in events:

        instance_seconds += (
            elapsed - previous_time
        ) * current

        if count > current:

            scale_ups += 1

            if first_scale_up is None:
                first_scale_up = elapsed

        elif count < current:

            scale_downs += 1

        current = count
        maximum = max(maximum, count)

        previous_time = elapsed

        points.append((elapsed, count))

    instance_seconds += (
        duration - previous_time
    ) * current

    points.append((duration, current))

    average_instances = (
        instance_seconds / duration
    )

    for elapsed, count in points:

        timeline_rows.append({

            "System": system,

            "Experiment": experiment_id,

            "ElapsedSeconds": round(elapsed, 3),

            "ActivePoolInstances": count,

            "TimingSource": timing_source

        })

    summaries.append({

        "System": system,

        "Experiment": experiment_id,

        "DurationSeconds": round(duration, 3),

        "InitialInstances": initial,

        "MaxInstances": maximum,

        "ScaleUps": scale_ups,

        "ScaleDowns": scale_downs,

        "FirstScaleUpSeconds": (
            round(first_scale_up, 3)
            if first_scale_up is not None
            else None
        ),

        "AverageInstances": round(
            average_instances, 4
        ),

        "PoolInstanceSeconds": round(
            instance_seconds, 3
        ),

        "SuccessfulRequests": successful,

        "SuccessfulRequestsPerInstanceSecond": round(
            successful / instance_seconds, 4
        ),

        "TimingSource": timing_source

    })


summary = pd.DataFrame(summaries)
timeline = pd.DataFrame(timeline_rows)

summary.to_csv(
    OUTPUT / "autoscaling_summary.csv",
    index=False
)

timeline.to_csv(
    OUTPUT / "autoscaling_timeline.csv",
    index=False
)

print("\nAutoscaling summary:\n")

print(summary.to_string(index=False))


# Generate timeline figures.

colors = {
    "System A": "#64748b",
    "System B": "#2563eb",
    "System C": "#16a34a"
}

labels = {
    "Exp-19": "Steady traffic",
    "Exp-20": "Peak traffic",
    "Exp-21": "Burst traffic"
}

for number, experiment_id in enumerate(
    ["Exp-19", "Exp-20", "Exp-21"],
    start=13
):

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    for system in [
        "System A", "System B", "System C"
    ]:

        data = timeline[
            (timeline["System"] == system) &
            (timeline["Experiment"] == experiment_id)
        ].sort_values("ElapsedSeconds")

        label = system

        if (
            system == "System B"
            and experiment_id == "Exp-21"
        ):
            label += " (estimated start)"

        ax.step(
            data["ElapsedSeconds"],
            data["ActivePoolInstances"],
            where="post",
            color=colors[system],
            linewidth=2.5,
            linestyle="--" if system == "System A" else "-",
            label=label
        )

    ax.set_title(
        f"{experiment_id}: {labels[experiment_id]}"
    )

    ax.set_xlabel("Elapsed time (seconds)")

    ax.set_ylabel("Active routing-pool instances")

    ax.set_ylim(1.5, 5.5)
    ax.set_yticks([2, 3, 4, 5])

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    filename = (
        f"{number}_autoscaling_{experiment_id.lower()}"
    )

    fig.savefig(
        FIGURES / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES / f"{filename}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {filename}")

print("\nAutoscaling analysis completed.")
print(f"Output directory: {OUTPUT}")