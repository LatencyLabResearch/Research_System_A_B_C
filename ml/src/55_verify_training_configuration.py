# 55_verify_training_configuration.py

from request_ml_training_config import (
    SYSTEMS,
    METHODS,
    SOURCE_SYSTEMS,
    TRAINING_FEATURES,
    EXCLUDED_FEATURES,
    TARGET_COLUMN,
    get_feature_sets,
    get_training_sizes,
)

from request_training_data_loader import (
    get_training_datasets,
    count_rows,
)

from request_feature_audit import FEATURE_AUDIT


EXPECTED_COUNTS = {
    "system_a": [5, 11, 14, 16],
    "system_b": [5, 12, 15, 17],
    "combined_ab": [5, 12, 15, 17],
}


assert len(TRAINING_FEATURES) == len(
    set(TRAINING_FEATURES)
)

assert TARGET_COLUMN not in TRAINING_FEATURES

assert not (
    set(TRAINING_FEATURES)
    & set(EXCLUDED_FEATURES)
)

assert set(TRAINING_FEATURES).issubset(
    FEATURE_AUDIT
)


for system in SYSTEMS:

    feature_sets = get_feature_sets(system)

    counts = [
        len(features)
        for features in feature_sets.values()
    ]

    assert counts == EXPECTED_COUNTS[system]

    families = list(
        feature_sets.values()
    )

    for previous, current in zip(
        families,
        families[1:],
    ):

        assert set(previous).issubset(
            current
        )

    for method in METHODS:

        print("\n" + "=" * 60)

        print("System:", system)

        print("Method:", method)

        print(
            "Sources:",
            SOURCE_SYSTEMS[system],
        )

        for split in [
            "train",
            "validation",
            "test",
        ]:

            total = count_rows(
                system,
                method,
                split,
            )

            assert total > 0

            print(
                f"{split}: {total:,} rows"
            )

            for source, dataset in (
                get_training_datasets(
                    system,
                    method,
                    split,
                )
            ):

                required = (
                    set(TRAINING_FEATURES)
                    | {
                        TARGET_COLUMN,
                        "request_id",
                    }
                )

                missing = (
                    required
                    - set(dataset.schema.names)
                )

                if missing:

                    raise ValueError(
                        f"{source}/{method}/{split}"
                        f" missing {missing}"
                    )

        total_train = count_rows(
            system,
            method,
            "train",
        )

        sizes = get_training_sizes(
            total_train
        )

        assert sizes[-1] == total_train

        print("Training levels:", sizes)

        print("Feature counts:", counts)


print("\nALL CONFIGURATION CHECKS PASSED")

# old 55_verify_training_configuration.py
# from request_ml_training_config import (
#     TRAINING_SYSTEMS,
#     METHODS,
#     TRAINING_FEATURES,
#     get_training_feature_sets,
# )

# from request_training_data_loader import (
#     count_rows,
#     load_training_sample,
# )

# for system in TRAINING_SYSTEMS:

#     print("\nSYSTEM:", system)

#     feature_sets = get_training_feature_sets(
#         system
#     )

#     for name, features in feature_sets.items():

#         assert "concurrent_users" not in features

#         print(
#             name,
#             len(features),
#             features,
#         )

#     for method in METHODS:

#         print("\nMETHOD:", method)

#         for split in [
#             "train",
#             "validation",
#             "test",
#         ]:

#             rows = count_rows(
#                 system,
#                 method,
#                 split,
#             )

#             assert rows > 0

#             print(split, rows)

#         sample = load_training_sample(
#             system,
#             method,
#             "train",
#             TRAINING_FEATURES,
#             max_rows=1000,
#         )

#         assert len(sample) == 1000

#         print("Training sample: PASS")

# print(
#     "\nALL TRAINING CONFIGURATION "
#     "CHECKS PASSED"
# )