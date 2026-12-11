
import json

from collections import Counter

import pandas as pd

from request_ml_config_v2 import (
    ALL_FEATURES,
    TRAINING_FEATURES,
    EXCLUDED_FEATURES,
    SYSTEMS,
    REPORT_ROOT,
    get_feature_sets,
)

from request_feature_audit import (
    FEATURE_AUDIT,
    VALID_STATUSES,
    get_approved_features,
    check_deployment_features,
    check_offline_features,
)


# ==================================================
# OUTPUT DIRECTORY
# ==================================================

OUTPUT_ROOT = (

    REPORT_ROOT

    / "feature_availability"

)

OUTPUT_ROOT.mkdir(

    parents=True,

    exist_ok=True,

)


# ==================================================
# VALIDATE FEATURE INVENTORY
# ==================================================

missing_features = sorted(

    set(ALL_FEATURES)

    - set(FEATURE_AUDIT)

)


unexpected_features = sorted(

    set(FEATURE_AUDIT)

    - set(ALL_FEATURES)

)


if missing_features or unexpected_features:

    raise ValueError(

        f"Missing features: {missing_features}; "

        f"Unexpected features: {unexpected_features}"

    )


# ==================================================
# LOAD REQUEST CONTEXT VERIFICATION EVIDENCE
# ==================================================

verification_path = (

    OUTPUT_ROOT

    / "request_context"

    / "all_configurations_summary.json"

)


if not verification_path.exists():

    raise FileNotFoundError(

        "Request context verification report "
        f"not found: {verification_path}"

    )


with open(

    verification_path,

    "r",

    encoding="utf-8",

) as file:

    verification_results = json.load(file)


expected_configurations = {

    ("system_a", "within_experiment"),

    ("system_a", "unseen_experiments"),

    ("system_b", "within_experiment"),

    ("system_b", "unseen_experiments"),

}


observed_configurations = {

    (result["system"], result["method"])

    for result in verification_results

}


if (

    observed_configurations
    != expected_configurations

    or len(verification_results) != 4

):

    raise ValueError(

        "Expected exactly four verification "
        "configurations."

    )


for result in verification_results:

    if (

        result["split"] != "train"

        or result["total_rows"] <= 0

        or not result["overall_passed"]

        or not result["static_mapping_passed"]

        or not result["payload_sanity_passed"]

    ):

        raise RuntimeError(

            "Request context verification failed: "

            + str(result)

        )


total_row_examinations = sum(

    result["total_rows"]

    for result in verification_results

)


# ==================================================
# BUILD FEATURE AUDIT REPORT
# ==================================================

records = []


for feature in ALL_FEATURES:

    information = FEATURE_AUDIT[feature]

    status = information["status"]


    if status not in VALID_STATUSES:

        raise ValueError(

            f"Invalid status for {feature}: {status}"

        )


    offline_allowed = check_offline_features(

        [feature],

        allow_experimental=True,

    )["allowed"]


    records.append({

        "feature": feature,

        **information,

        "offline_training_allowed":
            offline_allowed,

        "deployment_feature_approved":
            status == "approved",

        "runtime_verified": (

            status == "approved"

            and information.get(
                "runtime_integration"
            ) == "passed"

        ),

    })


audit_df = pd.DataFrame(records)


audit_df.to_csv(

    OUTPUT_ROOT

    / "feature_availability_audit.csv",

    index=False,

)


# ==================================================
# FEATURE FAMILY VALIDATION
# ==================================================

family_records = []


for system in SYSTEMS:

    feature_sets = get_feature_sets(system)


    for family_name, features in feature_sets.items():

        offline_result = check_offline_features(

            features,

            allow_experimental=(
                family_name == "F4_v2"
            ),

        )


        deployment_result = check_deployment_features(

            features

        )


        runtime_verified = all(

            FEATURE_AUDIT[feature]["status"]
            == "approved"

            and FEATURE_AUDIT[feature].get(
                "runtime_integration"
            ) == "passed"

            for feature in features

        )


        family_records.append({

            "system": system,

            "feature_set": family_name,

            "feature_count": len(features),

            "features": features,

            "offline_training_allowed":
                offline_result["allowed"],

            "deployment_feature_approved":
                deployment_result["approved"],

            "unapproved_features":
                deployment_result[
                    "unapproved_features"
                ],

            "runtime_verified":
                runtime_verified,

        })


        if not offline_result["allowed"]:

            raise RuntimeError(

                f"Invalid feature family: "

                f"{system} / {family_name}"

            )


family_df = pd.DataFrame(family_records)


family_df.to_csv(

    OUTPUT_ROOT

    / "feature_family_availability.csv",

    index=False,

)


# ==================================================
# SUMMARY REPORT
# ==================================================

status_counts = dict(

    Counter(

        information["status"]

        for information in FEATURE_AUDIT.values()

    )

)


summary = {

    "total_features": len(ALL_FEATURES),

    "offline_feature_inventory_count":
        len(TRAINING_FEATURES),

    "status_counts": status_counts,

    "approved_features":
        get_approved_features(),

    "excluded_features":
        EXCLUDED_FEATURES,

    "runtime_verified_features": [

        record["feature"]

        for record in records

        if record["runtime_verified"]

    ],

    "request_context_verification": {

        "configurations_checked":
            len(verification_results),

        "total_row_examinations":
            total_row_examinations,

        "all_configurations_passed":
            True,

        "unique_request_count":
            None,

        "payload_verification":
            "sanity_checks_only",

    },

    "feature_families":
        family_records,

    "deployment_validated":
        False,

}


with open(

    OUTPUT_ROOT

    / "feature_availability_summary.json",

    "w",

    encoding="utf-8",

) as file:

    json.dump(

        summary,

        file,

        indent=4,

        allow_nan=False,

    )


# ==================================================
# PRINT FINAL RESULTS
# ==================================================

print("\n" + "=" * 70)

print("FEATURE AVAILABILITY AUDIT")

print("=" * 70)


print(

    "\nTotal features:",

    len(ALL_FEATURES),

)


print(

    "Offline feature inventory:",

    len(TRAINING_FEATURES),

)


print(

    "Training row examinations:",

    f"{total_row_examinations:,}",

)


print("\nStatus counts:")


for status, count in sorted(
    status_counts.items()
):

    print(f"{status}: {count}")


print(

    "\nApproved features:",

    get_approved_features(),

)


print(

    "Excluded features:",

    EXCLUDED_FEATURES,

)


print("\nFeature family verification:")


print(

    family_df[[

        "system",

        "feature_set",

        "feature_count",

        "offline_training_allowed",

        "deployment_feature_approved",

        "runtime_verified",

    ]].to_string(index=False)

)


print(

    "\nReports saved to:",

    OUTPUT_ROOT,

)


print(

    "\nFEATURE AVAILABILITY AUDIT COMPLETED"

)


print(

    "Deployment validated: False"

)




# import json

# import pandas as pd

# from request_ml_config import (
#     ALL_FEATURES,
#     REPORT_ROOT,
# )

# from request_feature_audit import FEATURE_AUDIT


# OUTPUT_ROOT = (
#     REPORT_ROOT.parent
#     / "request_level_phase2"
#     / "feature_availability"
# )

# OUTPUT_ROOT.mkdir(
#     parents=True,
#     exist_ok=True,
# )


# if set(ALL_FEATURES) != set(FEATURE_AUDIT):

#     raise ValueError(
#         "Feature audit does not match ALL_FEATURES"
#     )


# records = []

# for feature in ALL_FEATURES:

#     information = FEATURE_AUDIT[feature]

#     records.append({

#         "feature": feature,

#         "status": information["status"],

#         "reason": information["reason"],

#     })


# frame = pd.DataFrame(records)

# frame.to_csv(

#     OUTPUT_ROOT / "feature_availability.csv",

#     index=False,

# )


# summary = {

#     "total_features": len(frame),

#     "status_counts": {

#         str(key): int(value)

#         for key, value
#         in frame["status"].value_counts().items()

#     },

#     "features": records,

# }


# (
#     OUTPUT_ROOT / "feature_availability.json"
# ).write_text(

#     json.dumps(summary, indent=2),

#     encoding="utf-8",

# )


# print(frame.to_string(index=False))

# print("\nFeature audit summary:")

# print(json.dumps(summary["status_counts"], indent=2))

# print("\nReports saved to:", OUTPUT_ROOT)
