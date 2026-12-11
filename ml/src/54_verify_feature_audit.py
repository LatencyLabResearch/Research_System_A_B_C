from collections import Counter

from request_feature_audit import (
    FEATURE_AUDIT,
    check_offline_features,
    check_deployment_features,
    assert_offline_features,
    assert_runtime_verified_features,
)

from request_ml_config_v2 import (
    ALL_FEATURES,
    TRAINING_FEATURES,
    SYSTEMS,
    get_feature_sets,
)


# ==================================================
# TEST 1: FEATURE INVENTORY
# ==================================================

assert len(ALL_FEATURES) == 18

assert len(TRAINING_FEATURES) == 17

assert set(ALL_FEATURES) == set(FEATURE_AUDIT)

print("Feature inventory: PASS")


# ==================================================
# TEST 2: STATUS COUNTS
# ==================================================

counts = Counter(

    information["status"]

    for information in FEATURE_AUDIT.values()

)

assert counts == {

    "approved": 1,

    "pending": 14,

    "experimental_only": 2,

    "excluded": 1,

}

print("Audit status counts: PASS")


# ==================================================
# TEST 3: EXCLUDED FEATURE
# ==================================================

result = check_offline_features(

    ["concurrent_users"],

    allow_experimental=True,

)

assert not result["allowed"]

print("Excluded feature protection: PASS")


# ==================================================
# TEST 4: EXPERIMENTAL FEATURE PROTECTION
# ==================================================

result = check_offline_features(

    ["traffic_pattern"],

    allow_experimental=False,

)

assert not result["allowed"]


result = check_offline_features(

    ["traffic_pattern"],

    allow_experimental=True,

)

assert result["allowed"]

print("Experimental feature protection: PASS")


# ==================================================
# TEST 5: UNKNOWN FEATURE PROTECTION
# ==================================================

result = check_offline_features(

    ["unknown_feature"]

)

assert not result["allowed"]

print("Unknown feature protection: PASS")


# ==================================================
# TEST 6: FEATURE FAMILY VALIDATION
# ==================================================

expected_counts = {

    "system_a": {

        "F1_v2": 5,

        "F2_v2": 11,

        "F3_v2": 14,

        "F4_v2": 16,

    },

    "system_b": {

        "F1_v2": 5,

        "F2_v2": 12,

        "F3_v2": 15,

        "F4_v2": 17,

    },

}


for system in SYSTEMS:

    feature_sets = get_feature_sets(system)


    for name, features in feature_sets.items():

        assert len(features) == (

            expected_counts[system][name]

        )


        assert len(features) == len(set(features))


        assert "concurrent_users" not in features


        assert_offline_features(

            features,

            allow_experimental=(

                name == "F4_v2"

            ),

        )


        result = check_deployment_features(features)

        assert not result["approved"]


        print(

            f"{system} / {name}: "

            f"{len(features)} features - PASS"

        )


# ==================================================
# TEST 7: RUNTIME DEPLOYMENT PROTECTION
# ==================================================

try:

    assert_runtime_verified_features(

        ["http_method"]

    )

except ValueError:

    print("Runtime deployment protection: PASS")

else:

    raise AssertionError(

        "Unverified runtime feature was accepted."

    )


# ==================================================
# FINAL RESULT
# ==================================================

print("\nALL FEATURE AUDIT TESTS PASSED")