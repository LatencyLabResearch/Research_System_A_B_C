
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from request_ml_config import (
    SPLIT_ROOT,
    TARGET_COLUMN,
    RANDOM_STATE,
    BATCH_SIZE,
)


def get_dataset(system, method, split):

    path = (
        SPLIT_ROOT
        / system
        / method
        / split
    )

    if not path.exists():
        raise FileNotFoundError(path)

    return ds.dataset(
        str(path),
        format="parquet",
        partitioning="hive",
    )


def load_sample(
    system,
    method,
    split,
    features,
    max_rows,
):

    dataset = get_dataset(
        system,
        method,
        split,
    )

    columns = list(dict.fromkeys(
        features + [TARGET_COLUMN]
    ))

    total_rows = dataset.count_rows()

    if total_rows == 0:
        raise ValueError("Empty dataset")

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    # Assign a random priority to every row.
    # Retain the rows with the smallest priorities.
    # This gives a bounded uniform random sample.

    retained = None
    priorities = np.empty(0)

    scanner = dataset.scanner(
        columns=columns,
        batch_size=BATCH_SIZE,
        use_threads=False,
    )

    for batch in scanner.to_batches():

        frame = batch.to_pandas()

        new_priorities = rng.random(
            len(frame)
        )

        if retained is None:

            retained = frame
            priorities = new_priorities

        else:

            retained = pd.concat(
                [retained, frame],
                ignore_index=True,
            )

            priorities = np.concatenate(
                [priorities, new_priorities]
            )

        if len(retained) > max_rows:

            indices = np.argpartition(
                priorities,
                max_rows - 1,
            )[:max_rows]

            retained = retained.iloc[
                indices
            ].reset_index(drop=True)

            priorities = priorities[indices]

    if retained is None or retained.empty:
        raise ValueError("No sampled records")

    retained = retained.reset_index(
        drop=True
    )

    print(
        f"{system}/{method}/{split}: "
        f"{len(retained):,} sampled "
        f"from {total_rows:,} records"
    )

    return retained

def iter_batches(
    system,
    method,
    split,
    columns,
):

    dataset = get_dataset(
        system,
        method,
        split,
    )

    scanner = dataset.scanner(
        columns=columns,
        batch_size=BATCH_SIZE,
        use_threads=False,
    )

    for batch in scanner.to_batches():

        yield batch.to_pandas()
 