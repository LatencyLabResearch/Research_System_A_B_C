
import copy
import math
import threading
import time


REQUIRED_FEATURES = [

    "cpu_utilization_pct",

    "memory_usage_mb",

    "active_connections",

    "event_loop_lag_ms",

    "rolling_avg_cpu_5s",

    "req_per_sec",

    "rolling_avg_latency_5s",

    "p95_latency_5s",

    "p99_latency_5s",
]


class TelemetryCache:

    def __init__(self, max_age_ms=2000):

        self.max_age_ms = max_age_ms

        self._cache = {}

        self._lock = threading.Lock()


    def validate(self, snapshot):

        if snapshot.get("healthy") is not True:

            raise ValueError("Instance not healthy")

        instance_id = snapshot.get("instance_id")

        if not isinstance(instance_id, str) or not instance_id:

            raise ValueError("Invalid instance ID")

        features = snapshot.get("features")

        if not isinstance(features, dict):

            raise ValueError("Missing telemetry features")

        for feature in REQUIRED_FEATURES:

            value = features.get(feature)

            if (

                isinstance(value, bool)

                or not isinstance(value, (int, float))

                or not math.isfinite(value)

                or value < 0
            ):

                raise ValueError(

                    f"Invalid feature: {feature}"
                )

        for feature in [

            "cpu_utilization_pct",

            "rolling_avg_cpu_5s",
        ]:

            if features[feature] > 100:

                raise ValueError(

                    f"Invalid CPU value: {feature}"
                )

        if (

            features["p95_latency_5s"]

            > features["p99_latency_5s"]
        ):

            raise ValueError(

                "Invalid percentile ordering"
            )

        now_ms = time.time() * 1000

        for field in [

            "snapshot_timestamp_ms",

            "resource_sample_timestamp_ms",
        ]:

            value = snapshot.get(field)

            if (

                isinstance(value, bool)

                or not isinstance(value, (int, float))

                or not math.isfinite(value)

                or value <= 0

                or value > now_ms
            ):

                raise ValueError(

                    f"Invalid timestamp: {field}"
                )

        if (

            snapshot["resource_sample_timestamp_ms"]

            > snapshot["snapshot_timestamp_ms"]
        ):

            raise ValueError(

                "Invalid timestamp ordering"
            )


    def update(self, snapshot):

        self.validate(snapshot)

        instance_id = snapshot["instance_id"]

        entry = copy.deepcopy(snapshot)

        entry["received_at_ms"] = (

            time.time() * 1000
        )

        with self._lock:

            previous = self._cache.get(instance_id)

            if previous is not None:

                if (

                    entry["snapshot_timestamp_ms"]

                    < previous["snapshot_timestamp_ms"]
                ):

                    raise ValueError(

                        "Out-of-order telemetry"
                    )

            self._cache[instance_id] = entry


    def get(self, instance_id):

        with self._lock:

            entry = self._cache.get(instance_id)

            if entry is None:

                return None

            entry = copy.deepcopy(entry)

        now_ms = time.time() * 1000

        oldest_timestamp = min(

            entry["snapshot_timestamp_ms"],

            entry["resource_sample_timestamp_ms"]
        )

        age_ms = now_ms - oldest_timestamp

        if age_ms < 0 or age_ms > self.max_age_ms:

            return None

        entry["telemetry_age_ms"] = age_ms

        return entry


    def remove(self, instance_id):

        with self._lock:

            self._cache.pop(instance_id, None)


    def get_all(self):

        with self._lock:

            instance_ids = list(self._cache.keys())

        results = {}

        for instance_id in instance_ids:

            entry = self.get(instance_id)

            if entry is not None:

                results[instance_id] = entry

        return results
