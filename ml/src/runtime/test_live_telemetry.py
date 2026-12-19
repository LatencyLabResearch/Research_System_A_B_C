
import argparse
import json
import time

from telemetry_cache import TelemetryCache

from telemetry_collector import TelemetryCollector


parser = argparse.ArgumentParser()

parser.add_argument(

    "--instance",

    action="append",

    required=True,

    help="instance-id=http://host:port"
)

parser.add_argument(

    "--seconds",

    type=int,

    default=15
)

args = parser.parse_args()


instances = {}

for item in args.instance:

    instance_id, url = item.split("=", 1)

    instances[instance_id] = url


cache = TelemetryCache(

    max_age_ms=2000
)


collector = TelemetryCollector(

    cache=cache,

    instances=instances,

    interval_seconds=1.0,

    timeout_seconds=0.8
)


observed_instances = set()


try:

    collector.start()

    deadline = time.monotonic() + args.seconds

    while time.monotonic() < deadline:

        time.sleep(1)

        snapshots = cache.get_all()

        observed_instances.update(

            snapshots.keys()
        )

        print()

        print("=" * 60)

        print("CURRENT TELEMETRY CACHE")

        print("=" * 60)

        print(

            json.dumps(

                snapshots,

                indent=4
            )
        )

finally:

    collector.stop()


missing = set(instances) - observed_instances


print()

print("Observed instances:", sorted(observed_instances))

print("Missing instances:", sorted(missing))


if missing:

    raise SystemExit(1)


print("LIVE TELEMETRY SMOKE TEST PASSED")
