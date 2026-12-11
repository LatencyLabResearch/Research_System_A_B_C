# request_feature_audit.py

FEATURE_AUDIT = {

    "http_method": {
        "status": "approved",
        "reason": "Available from the incoming HTTP request",
    },

    "endpoint_id": {
        "status": "pending",
        "reason": "Verify endpoint identification before routing",
    },

    "complexity_score": {
        "status": "pending",
        "reason": "Verify predefined endpoint mapping",
    },

    "db_query_count": {
        "status": "pending",
        "reason": "Verify expected count rather than executed count",
    },

    "payload_size_kb": {
        "status": "pending",
        "reason": "Verify equivalent payload measurement",
    },

    "instance_count": {
        "status": "pending",
        "reason": "Verify eligible instance registry",
    },

    "cpu_utilization_pct": {
        "status": "pending",
        "reason": "Verify pre-routing CPU telemetry",
    },

    "memory_usage_mb": {
        "status": "pending",
        "reason": "Verify pre-routing memory telemetry",
    },

    "active_connections": {
        "status": "pending",
        "reason": "Verify measurement timing and current request inclusion",
    },

    "event_loop_lag_ms": {
        "status": "pending",
        "reason": "Verify candidate-instance metric availability",
    },

    "rolling_avg_cpu_5s": {
        "status": "pending",
        "reason": "Verify historical window timing",
    },

    "rolling_avg_latency_5s": {
        "status": "pending",
        "reason": "Verify previously completed requests only",
    },

    "p95_latency_5s": {
        "status": "pending",
        "reason": "Verify historical latency calculation",
    },

    "p99_latency_5s": {
        "status": "pending",
        "reason": "Verify historical latency calculation",
    },

    "req_per_sec": {
        "status": "pending",
        "reason": "Verify request arrival window definition",
    },

    "concurrent_users": {
        "status": "experimental_only",
        "reason": "Currently obtained from k6 workload information",
    },

    "traffic_pattern": {
        "status": "experimental_only",
        "reason": "Currently a predefined experiment label",
    },

    "workload_type": {
        "status": "experimental_only",
        "reason": "Production availability has not been established",
    },
}

def get_approved_features():

    return [

        feature

        for feature, information
        in FEATURE_AUDIT.items()

        if information["status"] == "approved"

    ]

def check_deployment_features(features):

    unapproved = [

        feature

        for feature in features

        if FEATURE_AUDIT.get(
            feature, {}
        ).get("status") != "approved"

    ]

    return {
        "approved": len(unapproved) == 0,
        "unapproved_features": unapproved,
    }

def assert_deployment_features(features):

    result = check_deployment_features(features)

    if not result["approved"]:

        raise ValueError(
            "Unapproved deployment features: "
            + str(result["unapproved_features"])
        )