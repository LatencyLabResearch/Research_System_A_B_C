import json

import numpy as np
import pandas as pd

from request_ml_config_v2 import (
    SYSTEMS,
    METHODS,
    BATCH_SIZE,
    REPORT_ROOT,
)

from request_data_loader import get_dataset


# ==================================================
# EXPECTED ENDPOINT MAPPING
# ==================================================

EXPECTED_MAPPING = {

    "GET /api/users/:id": {
        "http_method": "GET",
        "complexity_score": 1,
        "db_query_count": 1,
    },

    "GET /api/orders/:id": {
        "http_method": "GET",
        "complexity_score": 1,
        "db_query_count": 1,
    },

    "POST /api/orders": {
        "http_method": "POST",
        "complexity_score": 2,
        "db_query_count": 2,
    },

    "PATCH /api/orders/:id/status": {
        "http_method": "PATCH",
        "complexity_score": 2,
        "db_query_count": 2,
    },

    "GET /api/reports/user-orders": {
        "http_method": "GET",
        "complexity_score": 3,
        "db_query_count": 1,
    },

    "GET /api/analytics/order-summary": {
        "http_method": "GET",
        "complexity_score": 3,
        "db_query_count": 1,
    },

}


# ==================================================
# FEATURES TO VERIFY
# ==================================================

FEATURES = [

    "endpoint_id",

    "http_method",

    "complexity_score",

    "db_query_count",

    "payload_size_kb",

]


# ==================================================
# OUTPUT DIRECTORY
# ==================================================

OUTPUT_ROOT = (
    REPORT_ROOT
    / "feature_availability"
    / "request_context"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ==================================================
# PROCESS ALL CONFIGURATIONS
# ==================================================

all_results = []

for system in SYSTEMS:

    for method in METHODS:

        print("\n" + "=" * 70)

        print("SYSTEM:", system)

        print("METHOD:", method)

        print("=" * 70)


        # ------------------------------------------
        # LOAD FULL TRAINING DATASET
        # ------------------------------------------

        dataset = get_dataset(
            system,
            method,
            "train",
        )


        total_rows = 0

        missing_rows = 0

        unknown_endpoint_rows = 0

        method_mismatch_rows = 0

        complexity_mismatch_rows = 0

        db_mismatch_rows = 0

        invalid_payload_rows = 0

        payload_precision_mismatch_rows = 0


        observed_endpoints = set()

        observed_mappings = set()

        payload_statistics = {}


        # ------------------------------------------
        # PROCESS DATA IN BATCHES
        # ------------------------------------------

        for batch in dataset.to_batches(

            columns=FEATURES,

            batch_size=BATCH_SIZE,

            use_threads=False,

        ):

            frame = batch.to_pandas()

            total_rows += len(frame)


            # --------------------------------------
            # CHECK MISSING VALUES
            # --------------------------------------

            missing_rows += int(

                frame[FEATURES]
                .isna()
                .any(axis=1)
                .sum()

            )


            # --------------------------------------
            # VERIFY ENDPOINT IDENTIFIERS
            # --------------------------------------

            observed_endpoints.update(

                frame["endpoint_id"]
                .dropna()
                .unique()
                .tolist()

            )

            known_mask = frame[
                "endpoint_id"
            ].isin(EXPECTED_MAPPING)

            unknown_endpoint_rows += int(

                (~known_mask).sum()

            )

            known = frame.loc[
                known_mask
            ].copy()


            # --------------------------------------
            # EXPECTED VALUES
            # --------------------------------------

            expected_method = known[
                "endpoint_id"
            ].map({

                key: value["http_method"]

                for key, value
                in EXPECTED_MAPPING.items()

            })


            expected_complexity = known[
                "endpoint_id"
            ].map({

                key: value["complexity_score"]

                for key, value
                in EXPECTED_MAPPING.items()

            })


            expected_db = known[
                "endpoint_id"
            ].map({

                key: value["db_query_count"]

                for key, value
                in EXPECTED_MAPPING.items()

            })


            # --------------------------------------
            # VERIFY HTTP METHOD
            # --------------------------------------

            method_mismatch_rows += int(

                (
                    known["http_method"]
                    != expected_method
                ).fillna(True).sum()

            )


            # --------------------------------------
            # VERIFY COMPLEXITY SCORE
            # --------------------------------------

            complexity_mismatch_rows += int(

                (
                    known["complexity_score"]
                    != expected_complexity
                ).fillna(True).sum()

            )


            # --------------------------------------
            # VERIFY DATABASE QUERY COUNT
            # --------------------------------------

            db_mismatch_rows += int(

                (
                    known["db_query_count"]
                    != expected_db
                ).fillna(True).sum()

            )


            # --------------------------------------
            # VERIFY PAYLOAD SIZE
            # --------------------------------------

            payload = pd.to_numeric(

                frame["payload_size_kb"],

                errors="coerce",

            ).to_numpy(
                dtype="float64"
            )


            valid_payload = (

                np.isfinite(payload)

                & (payload >= 0)

            )


            invalid_payload_rows += int(

                (~valid_payload).sum()

            )


            valid_values = payload[
                valid_payload
            ]


            # Check whether recorded values have
            # at most three decimal places.

            payload_precision_mismatch_rows += int(

                (
                    ~np.isclose(

                        valid_values,

                        np.round(valid_values, 3),

                        atol=0.0000001,

                        rtol=0,

                    )

                ).sum()

            )


            # --------------------------------------
            # COLLECT UNIQUE STATIC MAPPINGS
            # --------------------------------------

            mapping_columns = [

                "endpoint_id",

                "http_method",

                "complexity_score",

                "db_query_count",

            ]


            unique_rows = (

                frame[mapping_columns]

                .dropna()

                .drop_duplicates()

            )


            observed_mappings.update(

                unique_rows.itertuples(

                    index=False,

                    name=None,

                )

            )


            # --------------------------------------
            # PAYLOAD STATISTICS BY ENDPOINT
            # --------------------------------------

            valid_frame = frame.loc[

                valid_payload,

                [
                    "endpoint_id",
                    "payload_size_kb",
                ],

            ].copy()


            valid_frame["payload_size_kb"] = (
                pd.to_numeric(
                    valid_frame["payload_size_kb"]
                )
            )


            for endpoint, group in valid_frame.groupby(
                "endpoint_id"
            ):

                values = group[
                    "payload_size_kb"
                ]


                if endpoint not in payload_statistics:

                    payload_statistics[endpoint] = {

                        "count": 0,

                        "sum": 0.0,

                        "min": float("inf"),

                        "max": float("-inf"),

                        "zero_count": 0,

                    }


                stats = payload_statistics[
                    endpoint
                ]


                stats["count"] += len(values)

                stats["sum"] += float(
                    values.sum()
                )

                stats["min"] = min(

                    stats["min"],

                    float(values.min()),

                )

                stats["max"] = max(

                    stats["max"],

                    float(values.max()),

                )

                stats["zero_count"] += int(

                    (values == 0).sum()

                )


        # ------------------------------------------
        # VERIFY ENDPOINT COVERAGE
        # ------------------------------------------

        missing_endpoints = sorted(

            set(EXPECTED_MAPPING)

            - observed_endpoints

        )


        unexpected_endpoints = sorted(

            observed_endpoints

            - set(EXPECTED_MAPPING)

        )


        # ------------------------------------------
        # FINAL VERIFICATION RESULT
        # ------------------------------------------

        static_mapping_passed = (

            total_rows > 0

            and unknown_endpoint_rows == 0

            and method_mismatch_rows == 0

            and complexity_mismatch_rows == 0

            and db_mismatch_rows == 0

            and not missing_endpoints

        )


        payload_sanity_passed = (

            total_rows > 0

            and invalid_payload_rows == 0

            and payload_precision_mismatch_rows == 0

        )


        overall_passed = (

            static_mapping_passed

            and payload_sanity_passed

            and missing_rows == 0

        )


        result = {

            "system": system,

            "method": method,

            "split": "train",

            "total_rows": total_rows,

            "missing_rows": missing_rows,

            "observed_endpoint_count":
                len(observed_endpoints),

            "missing_endpoints":
                missing_endpoints,

            "unexpected_endpoints":
                unexpected_endpoints,

            "unknown_endpoint_rows":
                unknown_endpoint_rows,

            "http_method_mismatch_rows":
                method_mismatch_rows,

            "complexity_mismatch_rows":
                complexity_mismatch_rows,

            "db_query_count_mismatch_rows":
                db_mismatch_rows,

            "invalid_payload_rows":
                invalid_payload_rows,

            "payload_precision_mismatch_rows":
                payload_precision_mismatch_rows,

            "static_mapping_passed":
                static_mapping_passed,

            "payload_sanity_passed":
                payload_sanity_passed,

            "overall_passed":
                overall_passed,

            "deployment_validated":
                False,

        }


        # ------------------------------------------
        # CREATE OUTPUT FOLDER
        # ------------------------------------------

        output_dir = (

            OUTPUT_ROOT

            / system

            / method

        )


        output_dir.mkdir(

            parents=True,

            exist_ok=True,

        )


        # ------------------------------------------
        # SAVE VERIFICATION REPORT
        # ------------------------------------------

        with open(

            output_dir
            / "verification_report.json",

            "w",

            encoding="utf-8",

        ) as file:

            json.dump(

                result,

                file,

                indent=4,

                allow_nan=False,

            )


        # ------------------------------------------
        # SAVE OBSERVED ENDPOINT MAPPING
        # ------------------------------------------

        mapping_df = pd.DataFrame(

            list(observed_mappings),

            columns=[

                "endpoint_id",

                "http_method",

                "complexity_score",

                "db_query_count",

            ],

        ).sort_values("endpoint_id")


        mapping_df.to_csv(

            output_dir
            / "observed_endpoint_mapping.csv",

            index=False,

        )


        # ------------------------------------------
        # SAVE PAYLOAD STATISTICS
        # ------------------------------------------

        payload_results = []


        for endpoint, stats in sorted(
            payload_statistics.items()
        ):

            payload_results.append({

                "endpoint_id": endpoint,

                "request_count":
                    stats["count"],

                "min_payload_kb":
                    stats["min"],

                "max_payload_kb":
                    stats["max"],

                "mean_payload_kb":
                    stats["sum"] / stats["count"],

                "zero_payload_count":
                    stats["zero_count"],

            })


        pd.DataFrame(
            payload_results
        ).to_csv(

            output_dir
            / "payload_statistics.csv",

            index=False,

        )


        # ------------------------------------------
        # PRINT RESULTS
        # ------------------------------------------

        print(

            json.dumps(

                result,

                indent=4,

            )

        )


        print("\nObserved endpoint mapping:")

        print(

            mapping_df.to_string(
                index=False
            )

        )


        all_results.append(result)


# ==================================================
# SAVE COMBINED REPORT
# ==================================================

summary_df = pd.DataFrame(all_results)

summary_df.to_csv(

    OUTPUT_ROOT
    / "all_configurations_summary.csv",

    index=False,

)


with open(

    OUTPUT_ROOT
    / "all_configurations_summary.json",

    "w",

    encoding="utf-8",

) as file:

    json.dump(

        all_results,

        file,

        indent=4,

        allow_nan=False,

    )


print("\n" + "=" * 70)

print("FINAL REQUEST CONTEXT VERIFICATION")

print("=" * 70)


print(

    summary_df[[

        "system",

        "method",

        "total_rows",

        "static_mapping_passed",

        "payload_sanity_passed",

        "overall_passed",

    ]].to_string(index=False)

)


if not all_results or not all(

    result["overall_passed"]

    for result in all_results

):

    raise RuntimeError(

        "Request context verification failed. "
        "Inspect the generated reports."

    )


print(

    "\nALL TRAINING DATASET "
    "REQUEST CONTEXT CHECKS PASSED"

)