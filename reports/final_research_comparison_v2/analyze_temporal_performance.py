from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent

OUTPUT = ROOT / "temporal_analysis"
OUTPUT.mkdir(exist_ok=True)

WINDOW_SECONDS = 10


manifest = pd.read_csv(
    ROOT / "experiment_manifest.csv"
)

durations = pd.read_csv(
    ROOT / "autoscaling_analysis"
    / "execution_durations.csv"
)


performance_results = []
prediction_results = []
validation_results = []


def p95(values):

    return float(
        np.quantile(
            values,
            0.95,
            method="inverted_cdf"
        )
    )


for _, experiment in manifest.iterrows():

    system = experiment["System"]
    experiment_id = experiment["Experiment"]
    directory = Path(experiment["Directory"])

    print(f"\nAnalysing {system} - {experiment_id}")

    # Recover the workload duration.

    duration = float(

        durations.loc[

            (durations["System"] == system) &
            (durations["Experiment"] == experiment_id),

            "DerivedDurationSeconds"

        ].iloc[0]

    )

    # Recover the experiment start timestamp.

    timing_path = directory / "experiment_timing.json"

    if timing_path.exists():

        timing = json.loads(
            timing_path.read_text(
                encoding="utf-8-sig"
            )
        )

        start_time = pd.Timestamp(
            timing["StartTimeUTC"]
        )

        timing_source = "Recorded k6 start"

    elif (system, experiment_id) == (
        "System B", "Exp-21"
    ):

        start_time = pd.Timestamp(
            "2026-12-19T03:25:17.382Z"
        )

        timing_source = "Estimated start"

    else:

        raise FileNotFoundError(
            f"Missing timing file: {directory}"
        )

    # Load backend observations.

    files = sorted(
        directory.glob("actual_instance*.csv")
    )

    rows = pd.concat(

        [

            pd.read_csv(

                file,

                usecols=[
                    "request_id",
                    "timestamp",
                    "experiment_id",
                    "response_time_ms",
                    "status_code"
                ],

                dtype={"request_id": str}

            )

            for file in files

        ],

        ignore_index=True

    )

    if rows["request_id"].duplicated().any():
        raise ValueError("Duplicate request IDs")

    if not rows["experiment_id"].eq(
        experiment_id
    ).all():
        raise ValueError("Incorrect experiment IDs")

    rows["timestamp"] = pd.to_datetime(

        rows["timestamp"],

        utc=True,

        format="mixed",

        errors="raise"

    )

    rows["ElapsedSeconds"] = (

        rows["timestamp"] - start_time

    ).dt.total_seconds()

    total_records = len(rows)

    before_start = int(
        (rows["ElapsedSeconds"] < 0).sum()
    )

    after_end = int(
        (rows["ElapsedSeconds"] > duration).sum()
    )

    # Retain observations within the estimated
    # execution interval.

    rows = rows[

        rows["ElapsedSeconds"].between(
            0, duration
        )

    ].copy()

    if rows.empty:
        raise ValueError("No observations inside interval")

    rows["WindowStartSeconds"] = (

        rows["ElapsedSeconds"] // WINDOW_SECONDS

    ).astype(int) * WINDOW_SECONDS

    rows["Successful"] = rows[
        "status_code"
    ].between(200, 299)

    # Aggregate temporal backend performance.

    for window, subset in rows.groupby(
        "WindowStartSeconds"
    ):

        window_duration = min(
            WINDOW_SECONDS,
            duration - window
        )

        if window_duration <= 0:
            continue

        n = len(subset)

        success = int(
            subset["Successful"].sum()
        )

        latency = subset["response_time_ms"]

        success_latency = subset.loc[

            subset["Successful"],

            "response_time_ms"

        ]

        performance_results.append({

            "System": system,

            "Experiment": experiment_id,

            "WindowStartSeconds": window,

            "WindowDurationSeconds": window_duration,

            "Requests": n,

            "SuccessfulRequests": success,

            "FailedRequests": n - success,

            "FailureRatePct": (
                100 * (n - success) / n
            ),

            "BackendRPS": n / window_duration,

            "MeanLatencyMs": latency.mean(),

            "P95LatencyMs": p95(latency),

            "SuccessfulMeanLatencyMs": (
                success_latency.mean()
                if success > 0
                else None
            ),

            "TimingSource": timing_source

        })


    # System C: match prediction records to actuals.

    if system == "System C":

        prediction_file = directory / "predictions.jsonl"

        valid_predictions = {}

        seen_ids = set()

        with prediction_file.open(
            encoding="utf-8-sig"
        ) as handle:

            for line in handle:

                record = json.loads(line)

                request_id = record["request_id"]

                if request_id in seen_ids:

                    raise ValueError(
                        "Duplicate prediction request ID"
                    )

                seen_ids.add(request_id)

                if str(
                    record.get("prediction_success")
                ) != "1":

                    continue

                prediction = float(
                    record["prediction_ms"]
                )

                if not np.isfinite(prediction):

                    raise ValueError(
                        "Invalid prediction"
                    )

                valid_predictions[
                    request_id
                ] = prediction

        rows["PredictedMs"] = rows[
            "request_id"
        ].map(valid_predictions)

        for window, subset in rows.groupby(
            "WindowStartSeconds"
        ):

            matched = subset.dropna(
                subset=["PredictedMs"]
            )

            n = len(matched)

            prediction_results.append({

                "System": system,

                "Experiment": experiment_id,

                "WindowStartSeconds": window,

                "BackendRequests": len(subset),

                "MatchedPredictions": n,

                "BackendMatchedPredictionPct": (
                    100 * n / len(subset)
                ),

                "MeanPredictedMs": (
                    matched["PredictedMs"].mean()
                    if n > 0
                    else None
                ),

                "MeanActualMatchedMs": (
                    matched["response_time_ms"].mean()
                    if n > 0
                    else None
                ),

                "MAE": (

                    (
                        matched["PredictedMs"] -
                        matched["response_time_ms"]
                    ).abs().mean()

                    if n > 0
                    else None

                )

            })


    validation_results.append({

        "System": system,

        "Experiment": experiment_id,

        "TotalBackendRecords": total_records,

        "RecordsInsideInterval": len(rows),

        "BeforeStart": before_start,

        "AfterEnd": after_end,

        "ExcludedPct": (
            100 * (before_start + after_end)
            / total_records
        ),

        "TimingSource": timing_source

    })

    print(f"Total records: {total_records}")

    print(f"Inside interval: {len(rows)}")

    print(f"Before start: {before_start}")

    print(f"After end: {after_end}")


performance = pd.DataFrame(
    performance_results
)

predictions = pd.DataFrame(
    prediction_results
)

validation = pd.DataFrame(
    validation_results
)


performance.to_csv(

    OUTPUT / "temporal_performance.csv",

    index=False

)

predictions.to_csv(

    OUTPUT / "temporal_predictions.csv",

    index=False

)

validation.to_csv(

    OUTPUT / "temporal_validation.csv",

    index=False

)


print("\nTemporal data validation:")

print(validation.to_string(index=False))

print("\nPerformance windows:", len(performance))

print("Prediction windows:", len(predictions))

print("\nTemporal analysis completed.")

print(f"Output directory: {OUTPUT}")