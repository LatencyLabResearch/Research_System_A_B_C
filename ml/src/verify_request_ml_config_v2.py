import pyarrow.dataset as ds

from request_ml_config_v2 import (
    SYSTEMS,
    METHODS,
    SPLIT_ROOT,
    TARGET_COLUMN,
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    WORKLOAD_FEATURES,
    DEPLOYMENT_CANDIDATE_SETS,
    get_feature_sets,
)


EXPECTED_COUNTS = {
    "system_a": {
        "F1_v2": 5,
        "F2_v2": 11,
        "F3_v2": 14,
        "F4_v2": 17,
    },
    "system_b": {
        "F1_v2": 5,
        "F2_v2": 12,
        "F3_v2": 15,
        "F4_v2": 18,
    },
}


assert len(ALL_FEATURES) == 18

assert len(ALL_FEATURES) == len(set(ALL_FEATURES))

assert TARGET_COLUMN not in ALL_FEATURES

assert set(CATEGORICAL_FEATURES).issubset(
    ALL_FEATURES
)


for system in SYSTEMS:

    print("\n" + "=" * 70)
    print("SYSTEM:", system)
    print("=" * 70)

    feature_sets = get_feature_sets(system)

    previous_features = set()

    for name, features in feature_sets.items():

        print("\nFeature set:", name)
        print("Feature count:", len(features))

        assert len(features) == EXPECTED_COUNTS[
            system
        ][name]

        assert len(features) == len(set(features))

        assert previous_features.issubset(features)

        assert set(features).issubset(ALL_FEATURES)

        assert TARGET_COLUMN not in features

        if system == "system_a":

            assert "instance_count" not in features

        if system == "system_b":

            if name == "F1_v2":

                assert "instance_count" not in features

            else:

                assert "instance_count" in features

        if name in DEPLOYMENT_CANDIDATE_SETS:

            assert not set(features).intersection(
                WORKLOAD_FEATURES
            )

        for feature in features:

            print(" -", feature)

        previous_features = set(features)

    # Verify the actual dataset schemas.

    required_columns = set(
        ALL_FEATURES + [TARGET_COLUMN]
    )

    for method in METHODS:

        for split in [
            "train",
            "validation",
            "test",
        ]:

            path = (
                SPLIT_ROOT
                / system
                / method
                / split
            )

            if not path.exists():

                raise FileNotFoundError(path)

            dataset = ds.dataset(
                path,
                format="parquet",
                partitioning="hive",
            )

            missing = (
                required_columns
                - set(dataset.schema.names)
            )

            if missing:

                raise ValueError(
                    f"Missing columns in {path}: "
                    f"{sorted(missing)}"
                )

            print(
                f"\nVerified: "
                f"{system}/{method}/{split}"
            )


print("\n" + "=" * 70)
print("ALL CONFIGURATION CHECKS PASSED")
print("=" * 70)