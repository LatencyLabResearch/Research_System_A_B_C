from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent

OUTPUT = ROOT / "endpoint_analysis"
OUTPUT.mkdir(exist_ok=True)

manifest = pd.read_csv(
    ROOT / "experiment_manifest.csv"
)

backend = pd.read_csv(
    ROOT / "backend_comparison.csv"
)


ENDPOINTS = {
    "GET /api/users/:id": (
        "L1", "Lightweight"
    ),
    "GET /api/orders/:id": (
        "L2", "Lightweight"
    ),
    "POST /api/orders": (
        "M1", "Medium"
    ),
    "PATCH /api/orders/:id/status": (
        "M2", "Medium"
    ),
    "GET /api/reports/user-orders": (
        "H1", "Heavyweight"
    ),
    "GET /api/analytics/order-summary": (
        "H2", "Heavyweight"
    )
}


COLUMNS = [
    "request_id",
    "experiment_id",
    "endpoint_id",
    "status_code",
    "response_time_ms"
]


endpoint_results = []
group_results = []
validation_results = []


def percentile(values, q):

    # Nearest-rank percentile, consistent with
    # the earlier PowerShell analysis.

    return float(
        np.quantile(
            values,
            q,
            method="inverted_cdf"
        )
    )


def summarize(rows, total_experiment_requests):

    latency = rows["response_time_ms"]

    success_mask = rows["status_code"].between(
        200, 299
    )

    successful = int(success_mask.sum())

    total = len(rows)

    failed = total - successful

    success_latency = rows.loc[
        success_mask,
        "response_time_ms"
    ]

    return {

        "TotalRequests": total,

        "SuccessfulRequests": successful,

        "FailedRequests": failed,

        "FailureRatePct": round(
            100 * failed / total, 6
        ),

        "TrafficSharePct": round(
            100 * total / total_experiment_requests,
            4
        ),

        "MeanLatencyMs": round(
            latency.mean(), 4
        ),

        "P50LatencyMs": round(
            percentile(latency, 0.50), 4
        ),

        "P95LatencyMs": round(
            percentile(latency, 0.95), 4
        ),

        "P99LatencyMs": round(
            percentile(latency, 0.99), 4
        ),

        "MaxLatencyMs": round(
            latency.max(), 4
        ),

        "SuccessfulMeanLatencyMs": (
            round(success_latency.mean(), 4)
            if successful > 0
            else None
        ),

        "SuccessfulP95LatencyMs": (
            round(
                percentile(success_latency, 0.95),
                4
            )
            if successful > 0
            else None
        )
    }


for _, experiment in manifest.iterrows():

    system = experiment["System"]

    experiment_id = experiment["Experiment"]

    directory = Path(experiment["Directory"])

    print(f"\nAnalysing {system} - {experiment_id}")

    files = sorted(
        directory.glob("actual_instance*.csv")
    )

    if not files:

        raise FileNotFoundError(
            f"No backend CSVs in {directory}"
        )

    # Load only the columns needed for analysis.

    rows = pd.concat(
        [
            pd.read_csv(
                file,
                usecols=COLUMNS,
                dtype={"request_id": str}
            )
            for file in files
        ],
        ignore_index=True
    )

    # Validate experiment identity.

    if not rows["experiment_id"].eq(
        experiment_id
    ).all():

        raise ValueError(
            f"Unexpected experiment IDs: {directory}"
        )

    # Validate request IDs.

    if rows["request_id"].isna().any():

        raise ValueError(
            f"Missing request IDs: {directory}"
        )

    duplicates = int(
        rows["request_id"].duplicated().sum()
    )

    if duplicates:

        raise ValueError(
            f"{duplicates} duplicate request IDs"
        )

    # Validate backend record count.

    expected = backend[
        (backend["System"] == system) &
        (backend["Experiment"] == experiment_id)
    ]

    if len(expected) != 1:

        raise ValueError(
            "Missing or duplicate backend summary"
        )

    expected_count = int(
        expected["BackendRecords"].iloc[0]
    )

    if len(rows) != expected_count:

        raise ValueError(
            f"Record count mismatch: "
            f"{len(rows)} vs {expected_count}"
        )

    # Convert latency and status to numeric values.

    rows["response_time_ms"] = pd.to_numeric(
        rows["response_time_ms"],
        errors="raise"
    )

    rows["status_code"] = pd.to_numeric(
        rows["status_code"],
        errors="raise"
    )

    latency = rows["response_time_ms"]
    statuses = rows["status_code"]

    if (
        not np.isfinite(latency).all()
        or (latency < 0).any()
    ):

        raise ValueError(
            "Invalid latency values"
        )

    if (
        not np.isfinite(statuses).all()
        or (statuses % 1 != 0).any()
        or not statuses.between(100, 599).all()
    ):

        raise ValueError(
            "Invalid HTTP status values"
        )

    # Validate all six endpoint identities.

    observed = set(
        rows["endpoint_id"].unique()
    )

    if observed != set(ENDPOINTS):

        raise ValueError(
            f"Unexpected endpoint set: {observed}"
        )

    rows["EndpointCode"] = rows[
        "endpoint_id"
    ].map(
        lambda x: ENDPOINTS[x][0]
    )

    rows["ComplexityGroup"] = rows[
        "endpoint_id"
    ].map(
        lambda x: ENDPOINTS[x][1]
    )

    total = len(rows)

    # Generate endpoint-level performance results.

    for endpoint, subset in rows.groupby(
        "endpoint_id"
    ):

        endpoint_code, complexity = ENDPOINTS[
            endpoint
        ]

        endpoint_results.append({

            "System": system,

            "Experiment": experiment_id,

            "EndpointCode": endpoint_code,

            "Endpoint": endpoint,

            "ComplexityGroup": complexity,

            **summarize(subset, total)

        })

    # Generate complexity-group performance results.

    for complexity, subset in rows.groupby(
        "ComplexityGroup"
    ):

        group_results.append({

            "System": system,

            "Experiment": experiment_id,

            "ComplexityGroup": complexity,

            **summarize(subset, total)

        })

    validation_results.append({

        "System": system,

        "Experiment": experiment_id,

        "BackendFiles": len(files),

        "ExpectedRecords": expected_count,

        "ActualRecords": total,

        "DuplicateRequestIDs": duplicates,

        "UniqueEndpoints": len(observed)

    })

    print(f"Records: {total:,}")
    print(f"Duplicate IDs: {duplicates}")
    print(f"Unique endpoints: {len(observed)}")


endpoint_df = pd.DataFrame(endpoint_results)

group_df = pd.DataFrame(group_results)

validation_df = pd.DataFrame(validation_results)


if len(endpoint_df) != 54:
    raise ValueError("Expected 54 endpoint records")

if len(group_df) != 27:
    raise ValueError("Expected 27 complexity records")


endpoint_df.to_csv(
    OUTPUT / "endpoint_performance_comparison.csv",
    index=False
)

group_df.to_csv(
    OUTPUT / "complexity_group_comparison.csv",
    index=False
)

validation_df.to_csv(
    OUTPUT / "endpoint_data_validation.csv",
    index=False
)


print("\nEndpoint records:", len(endpoint_df))

print("Complexity group records:", len(group_df))

print("Validation records:", len(validation_df))

print("\nAll endpoint analyses completed.")

print(f"Output directory: {OUTPUT}")