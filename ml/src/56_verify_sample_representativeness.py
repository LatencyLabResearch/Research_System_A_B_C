# 56_verify_sample_representativeness.py

import argparse
import hashlib

import numpy as np
import pandas as pd

from collections import Counter

from request_ml_training_config import (
    SYSTEMS,
    METHODS,
    REPORT_ROOT,
    TARGET_COLUMN,
    SAMPLING_SEED,
    get_training_sizes,
)

from request_training_data_loader import (
    count_rows,
    iter_training_batches,
    load_nested_sample,
)

from request_ml_utils_v2 import save_json


parser = argparse.ArgumentParser()

parser.add_argument(
    "--system",
    choices=SYSTEMS,
    required=True,
)

parser.add_argument(
    "--method",
    choices=METHODS,
    required=True,
)

args = parser.parse_args()


GROUP_COLUMNS = [
    "source_system",
    "source_experiment",
    "endpoint_id",
    "traffic_pattern",
    "workload_type",
    "instance_count",
    "latency_band",
]


def add_latency_band(frame):

    frame["latency_band"] = pd.cut(
        frame[TARGET_COLUMN],
        bins=[
            -np.inf,
            100,
            500,
            1000,
            3000,
            np.inf,
        ],
        labels=[
            "0-100",
            "100-500",
            "500-1000",
            "1000-3000",
            "above-3000",
        ],
    )

    return frame


def update_counts(counters, frame):

    frame = add_latency_band(frame)

    for column in GROUP_COLUMNS:

        values = (
            frame[column]
            .astype(str)
            .value_counts()
        )

        counters[column].update(
            values.to_dict()
        )


def identity_digest(frame):

    digest = hashlib.sha256()

    for system, request_id in zip(
        frame["source_system"],
        frame["request_id"],
    ):

        digest.update(
            f"{system}|{request_id}\n".encode()
        )

    return digest.hexdigest()


columns = [
    "source_system",
    "source_experiment",
    "endpoint_id",
    "traffic_pattern",
    "workload_type",
    "instance_count",
    TARGET_COLUMN,
]

total_rows = count_rows(
    args.system,
    args.method,
    "train",
)

sizes = get_training_sizes(total_rows)

output_dir = (
    REPORT_ROOT
    / "sample_verification"
    / args.system
    / args.method
)

output_dir.mkdir(
    parents=True,
    exist_ok=True,
)

full_counts = {
    column: Counter()
    for column in GROUP_COLUMNS
}


# Scan the full training dataset

for batch in iter_training_batches(
    args.system,
    args.method,
    "train",
    columns,
):

    update_counts(
        full_counts,
        batch,
    )


previous_size = 0

previous_digest = None

summary = []

distribution_results = []


for size in sizes:

    if size == total_rows:

        # The complete source partition
        # contains every sampled request.

        summary.append({
            "sample_size": size,
            "coverage_pct": 100.0,
            "nested_by_construction": True,
            "mode": "full",
        })

        continue

    print(
        f"Verifying {size:,} records"
    )

    sample = load_nested_sample(
        args.system,
        args.method,
        columns,
        size,
    )

    assert len(sample) == size

    duplicates = sample.duplicated(
        [
            "source_system",
            "request_id",
        ]
    ).sum()

    assert duplicates == 0

    if previous_digest is not None:

        current_prefix_digest = (
            identity_digest(
                sample.iloc[:previous_size]
            )
        )

        assert (
            current_prefix_digest
            == previous_digest
        ), "Nested sampling verification failed"

    previous_digest = identity_digest(
        sample
    )

    previous_size = size

    sample_counts = {
        column: Counter()
        for column in GROUP_COLUMNS
    }

    update_counts(
        sample_counts,
        sample,
    )

    for column in GROUP_COLUMNS:

        for value, full_count in (
            full_counts[column].items()
        ):

            sample_count = (
                sample_counts[column].get(
                    value,
                    0,
                )
            )

            full_pct = (
                full_count / total_rows * 100
            )

            sample_pct = (
                sample_count / size * 100
            )

            distribution_results.append({
                "sample_size": size,
                "attribute": column,
                "category": value,
                "full_count": full_count,
                "sample_count": sample_count,
                "full_pct": full_pct,
                "sample_pct": sample_pct,
                "difference_pp": (
                    sample_pct - full_pct
                ),
            })

    summary.append({
        "sample_size": size,
        "coverage_pct": (
            size / total_rows * 100
        ),
        "duplicate_requests": int(duplicates),
        "nested_verified": True,
        "sampling_seed": SAMPLING_SEED,
        "identity_sha256": previous_digest,
    })

    del sample


pd.DataFrame(
    distribution_results
).to_csv(
    output_dir / "distribution_comparison.csv",
    index=False,
)

save_json(
    output_dir / "sampling_verification.json",
    summary,
)

print(
    "\nNESTED SAMPLING VERIFICATION COMPLETED"
)