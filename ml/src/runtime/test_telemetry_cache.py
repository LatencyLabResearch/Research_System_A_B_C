
import copy
import time

from ml.src.runtime.telemetry_cache import TelemetryCache


def create_snapshot(instance_id, cpu):

    now_ms = int(time.time() * 1000)

    return {

        "instance_id": instance_id,

        "healthy": True,

        "snapshot_timestamp_ms": now_ms,

        "resource_sample_timestamp_ms": now_ms,

        "features": {

            "cpu_utilization_pct": cpu,

            "memory_usage_mb": 200.0,

            "active_connections": 10,

            "event_loop_lag_ms": 2.0,

            "rolling_avg_cpu_5s": 30.0,

            "req_per_sec": 25.0,

            "rolling_avg_latency_5s": 100.0,

            "p95_latency_5s": 180.0,

            "p99_latency_5s": 250.0,
        }
    }


cache = TelemetryCache(max_age_ms=2000)


# TEST 1: Empty cache

assert cache.get("instance-1") is None

print("[PASS] Empty cache")


# TEST 2: Store telemetry

cache.update(

    create_snapshot("instance-1", 25)
)

entry = cache.get("instance-1")

assert entry is not None

assert entry["features"]["cpu_utilization_pct"] == 25

print("[PASS] Store telemetry")


# TEST 3: Update telemetry

cache.update(

    create_snapshot("instance-1", 75)
)

entry = cache.get("instance-1")

assert entry["features"]["cpu_utilization_pct"] == 75

print("[PASS] Update telemetry")


# TEST 4: Multiple instances

cache.update(

    create_snapshot("instance-2", 35)
)

assert len(cache.get_all()) == 2

print("[PASS] Multiple instances")


# TEST 5: Reject invalid CPU

try:

    cache.update(

        create_snapshot("instance-3", 150)
    )

except ValueError:

    print("[PASS] Invalid CPU rejected")

else:

    raise AssertionError(

        "Invalid CPU was accepted"
    )


# TEST 6: Missing feature

invalid = create_snapshot("instance-3", 40)

del invalid["features"]["memory_usage_mb"]

try:

    cache.update(invalid)

except ValueError:

    print("[PASS] Missing feature rejected")

else:

    raise AssertionError(

        "Missing feature was accepted"
    )


# TEST 7: Reject stale telemetry

stale = create_snapshot("instance-4", 40)

stale["snapshot_timestamp_ms"] -= 5000

stale["resource_sample_timestamp_ms"] -= 5000

cache.update(stale)

assert cache.get("instance-4") is None

print("[PASS] Stale telemetry rejected")


# TEST 8: Remove instance

cache.remove("instance-2")

assert cache.get("instance-2") is None

print("[PASS] Instance removal")


# TEST 9: Protect stored data from external changes

snapshot = create_snapshot("instance-5", 20)

cache.update(snapshot)

snapshot["features"]["cpu_utilization_pct"] = 99

assert (

    cache.get("instance-5")

    ["features"]["cpu_utilization_pct"] == 20
)

print("[PASS] Cache isolation")


print()

print("=" * 50)

print("ALL 9 TELEMETRY CACHE TESTS PASSED")

print("=" * 50)
