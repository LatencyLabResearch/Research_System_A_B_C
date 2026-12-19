
import json
import threading
import time

from concurrent.futures import ThreadPoolExecutor

from urllib.request import urlopen


class TelemetryCollector:

    def __init__(

        self,

        cache,

        instances,

        interval_seconds=1.0,

        timeout_seconds=0.8,
    ):

        self.cache = cache

        self.instances = dict(instances)

        self.interval_seconds = interval_seconds

        self.timeout_seconds = timeout_seconds

        self._stop_event = threading.Event()

        self._thread = None


    def collect_instance(self, instance_id, base_url):

        url = (

            base_url.rstrip("/")

            + "/internal/telemetry"
        )

        try:

            with urlopen(

                url,

                timeout=self.timeout_seconds,

            ) as response:

                if response.status != 200:

                    raise RuntimeError(

                        f"HTTP {response.status}"
                    )

                snapshot = json.loads(

                    response.read().decode("utf-8")
                )

            if snapshot.get("instance_id") != instance_id:

                raise ValueError(

                    "Instance identity mismatch"
                )

            self.cache.update(snapshot)

            print(

                f"[UPDATED] {instance_id}",

                flush=True
            )

        except Exception as error:

            self.cache.remove(instance_id)

            print(

                f"[FAILED] {instance_id}: {error}",

                flush=True
            )


    def collect_once(self):

        if not self.instances:

            return

        with ThreadPoolExecutor(

            max_workers=len(self.instances)

        ) as executor:

            futures = [

                executor.submit(

                    self.collect_instance,

                    instance_id,

                    base_url
                )

                for instance_id, base_url

                in self.instances.items()
            ]

            for future in futures:

                future.result()


    def _run(self):

        while not self._stop_event.is_set():

            started = time.monotonic()

            self.collect_once()

            elapsed = time.monotonic() - started

            remaining = max(

                0,

                self.interval_seconds - elapsed
            )

            self._stop_event.wait(remaining)


    def start(self):

        if self._thread is not None:

            raise RuntimeError(

                "Collector already started"
            )

        self._stop_event.clear()

        self._thread = threading.Thread(

            target=self._run,

            daemon=True
        )

        self._thread.start()


    def stop(self):

        self._stop_event.set()

        if self._thread is not None:

            self._thread.join()

            self._thread = None
