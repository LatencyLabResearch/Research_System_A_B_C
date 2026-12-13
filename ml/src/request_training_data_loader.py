# request_training_data_loader.py

import hashlib

import numpy as np
import pandas as pd

from request_data_loader import get_dataset

from request_ml_training_config import (
    SOURCE_SYSTEMS,
    TARGET_COLUMN,
    BATCH_SIZE,
    SAMPLING_SEED,
)

# ==========================================
# 1. Get source datasets
# ==========================================

def get_training_datasets(system, method, split):

    for source_system in SOURCE_SYSTEMS[system]:

        dataset = get_dataset(
            source_system,
            method,
            split,
        )

        yield source_system, dataset


# ==========================================
# 2. Count all available records
# ==========================================

def count_rows(system, method, split):

    total = 0

    for _, dataset in get_training_datasets(
        system,
        method,
        split,
    ):

        total += dataset.count_rows()

    return total


# ==========================================
# 3. Read dataset in batches
# ==========================================

def iter_training_batches(
    system,
    method,
    split,
    columns,
):

    columns = list(dict.fromkeys(columns))

    physical_columns = [
        column
        for column in columns
        if column != "source_system"
    ]

    for source_system, dataset in (
        get_training_datasets(
            system,
            method,
            split,
        )
    ):

        missing = (
            set(physical_columns)
            - set(dataset.schema.names)
        )

        if missing:
            raise ValueError(
                f"Missing columns: {missing}"
            )

        for batch in dataset.to_batches(
            columns=physical_columns,
            batch_size=BATCH_SIZE,
            use_threads=False,
        ):

            frame = batch.to_pandas()

            if "source_system" in columns:

                frame["source_system"] = (
                    source_system
                )

            yield frame[columns]


# ==========================================
# 4. Deterministic sampling priority
# ==========================================

def calculate_priority(
    source_system,
    request_id,
    seed,
):

    key = (
        f"{seed}|"
        f"{source_system}|"
        f"{request_id}"
    )

    digest = hashlib.blake2b(
        key.encode("utf-8"),
        digest_size=8,
    ).digest()

    return int.from_bytes(
        digest,
        byteorder="big",
        signed=False,
    )


# ==========================================
# 5. Memory-efficient nested sampling
# ==========================================

def load_nested_sample(
    system,
    method,
    features,
    max_rows,
    seed=SAMPLING_SEED,
):

    if max_rows <= 0:
        raise ValueError(
            "max_rows must be positive"
        )

    columns = list(
        dict.fromkeys(
            features
            + [
                TARGET_COLUMN,
                "request_id",
                "source_system",
            ]
        )
    )

    retained = None

    for batch in iter_training_batches(
        system,
        method,
        "train",
        columns,
    ):

        if batch["request_id"].isna().any():
            raise ValueError(
                "Missing request identifiers"
            )

        batch["_priority"] = np.fromiter(
            (
                calculate_priority(
                    source_system,
                    request_id,
                    seed,
                )
                for source_system, request_id
                in zip(
                    batch["source_system"],
                    batch["request_id"],
                )
            ),
            dtype=np.uint64,
            count=len(batch),
        )

        if retained is None:

            retained = batch

        else:

            retained = pd.concat(
                [retained, batch],
                ignore_index=True,
            )

        if len(retained) > max_rows:

            retained = (
                retained
                .sort_values(
                    [
                        "_priority",
                        "source_system",
                        "request_id",
                    ],
                    kind="stable",
                )
                .head(max_rows)
                .reset_index(drop=True)
            )

    if retained is None:
        raise ValueError(
            "Training dataset is empty"
        )

    retained = retained.sort_values(
        [
            "_priority",
            "source_system",
            "request_id",
        ],
        kind="stable",
    ).reset_index(drop=True)

    return retained


# ==========================================
# 6. Full dataset loading
# ==========================================

def load_full_split(
    system,
    method,
    split,
    features,
):

    columns = list(
        dict.fromkeys(
            features + [TARGET_COLUMN]
        )
    )

    frames = []

    for batch in iter_training_batches(
        system,
        method,
        split,
        columns,
    ):

        frames.append(batch)

    if not frames:
        raise ValueError(
            "Dataset is empty"
        )

    return pd.concat(
        frames,
        ignore_index=True,
    )

# old request_training_data_loader.py

# import numpy as np
# import pandas as pd

# from request_data_loader import get_dataset

# from request_ml_training_config import (
#     TRAINING_SYSTEMS,
#     COMBINED_SYSTEM,
#     METHODS,
#     TARGET_COLUMN,
#     RANDOM_STATE,
#     BATCH_SIZE,
# )

# def get_source_systems(system):

#     if system not in TRAINING_SYSTEMS:
#         raise ValueError(
#             f"Invalid system: {system}"
#         )

#     if system == COMBINED_SYSTEM:
#         return [
#             "system_a",
#             "system_b",
#         ]

#     return [system]

# def count_rows(system, method, split):

#     return sum(

#         get_dataset(
#             source,
#             method,
#             split,
#         ).count_rows()

#         for source in get_source_systems(system)

#     )

# def iter_training_batches(
#     system,
#     method,
#     split,
#     columns,
# ):

#     if method not in METHODS:
#         raise ValueError(
#             f"Invalid method: {method}"
#         )

#     if split not in {
#         "train",
#         "validation",
#         "test",
#     }:
#         raise ValueError(
#             f"Invalid split: {split}"
#         )

#     columns = list(dict.fromkeys(columns))

#     for source in get_source_systems(system):

#         dataset = get_dataset(
#             source,
#             method,
#             split,
#         )

#         for batch in dataset.to_batches(
#             columns=columns,
#             batch_size=BATCH_SIZE,
#             use_threads=False,
#         ):

#             frame = batch.to_pandas()

#             yield frame

# def load_training_sample(
#     system,
#     method,
#     split,
#     features,
#     max_rows,
# ):

#     if max_rows <= 0:
#         raise ValueError(
#             "max_rows must be positive"
#         )

#     columns = list(dict.fromkeys(
#         features + [TARGET_COLUMN]
#     ))

#     rng = np.random.default_rng(
#         RANDOM_STATE
#     )

#     retained = None
#     retained_priorities = None

#     for frame in iter_training_batches(
#         system,
#         method,
#         split,
#         columns,
#     ):

#         priorities = rng.random(
#             len(frame)
#         )

#         if retained is None:

#             retained = frame

#             retained_priorities = priorities

#         else:

#             retained = pd.concat(
#                 [retained, frame],
#                 ignore_index=True,
#             )

#             retained_priorities = np.concatenate(
#                 [
#                     retained_priorities,
#                     priorities,
#                 ]
#             )

#         if len(retained) > max_rows:

#             indices = np.argpartition(
#                 retained_priorities,
#                 max_rows - 1,
#             )[:max_rows]

#             retained = retained.iloc[
#                 indices
#             ].reset_index(drop=True)

#             retained_priorities = (
#                 retained_priorities[indices]
#             )

#     if retained is None or retained.empty:
#         raise RuntimeError(
#             "Dataset contains no records"
#         )

#     # Stable priority order makes smaller
#     # nested samples reproducible.

#     order = np.argsort(
#         retained_priorities
#     )

#     return retained.iloc[
#         order
#     ].reset_index(drop=True)