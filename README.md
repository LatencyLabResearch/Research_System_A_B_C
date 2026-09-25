# Research

A load-balancing research testbed for comparing static and reactive load-balancing approaches.

Both systems use the same application image and shared infrastructure versions so that experimental results remain comparable.

| | System A | System B |
|---|---|---|
| Load balancer | Nginx (static round-robin) | OpenResty (Lua round-robin over a dynamic pool) |
| Backends | 3 fixed (`instance1-3`) | 2 base + up to 3 standby (`instance1-5`) |
| Scaling | None | CPU-based autoscaler (`common/autoscaler`) |
| Entry point | `http://localhost:3000` | `http://localhost:3000` |

## Project Layout

```text
ml-framework-V3/
│
├── .env
│
├── common/
│   ├── app/                         # Shared backend
│   │   ├── Dockerfile
│   │   ├── package.json
│   │   ├── package-lock.json
│   │   └── src/
│   │       ├── config/
│   │       ├── database/
│   │       ├── middleware/
│   │       ├── routes/
│   │       └── server/
│   │
│   ├── autoscaler/                  # System B only
│   │
│   ├── nginx/
│   │   └── common-http.conf        # Shared by System A and System B
│   │
│   └── postgres/
│       └── postgres.yml             # Shared PostgreSQL service
│
├── system-a/
│   ├── docker-compose.yml
│   └── nginx/
│       └── nginx.conf
│
├── system-b/
│   ├── docker-compose.yml
│   └── nginx/
│       ├── nginx.conf
│       └── lua/
│           ├── balancer.lua
│           ├── pool_update.lua
│           └── instance_count.lua
````

## Docker Images

The application and autoscaler images are already built and available:

```text
vipusa/research-common-app:1.0.0
vipusa/research-autoscaler:1.0.0
```

Testers do not need to build the images.

The Compose files reference the pinned images directly using `pull_policy: missing`. If an image is not available locally, Docker pulls it automatically on the first run.

## Running the Systems

### Windows (PowerShell)

The helper scripts are Bash scripts. On Windows, run the Docker Compose commands directly.

Because the Compose files use variables from the root `.env` file, every Compose command must include:

```powershell
--env-file ../.env
```

### System A

System A uses three fixed backend instances.

Start from a clean database:

```powershell
cd system-a

docker compose --env-file ../.env down -v
docker compose --env-file ../.env up -d --wait
```

The services are:

* PostgreSQL
* `instance1`
* `instance2`
* `instance3`
* Nginx

### System B

System B starts with two active backend instances:

* `instance1`
* `instance2`

The autoscaler controls `instance3`, `instance4`, and `instance5`.

Therefore, the standby containers must be **created but not started** before starting the always-on services. A normal `docker compose up` would start all five instances and bypass the autoscaler.

Start from a clean database:

```powershell
cd system-b

docker compose --env-file ../.env down -v

docker compose --env-file ../.env create instance3 instance4 instance5

docker compose --env-file ../.env up -d --wait postgres instance1 instance2 nginx autoscaler
```

The autoscaler can then start or stop the standby instances according to CPU usage.

### Stop the System and Delete the Database Volume

Run this from the relevant system directory:

```powershell
docker compose --env-file ../.env down -v
```

The `-v` option removes the PostgreSQL volume.

The Bash `run.sh` script also removes the database volume before each run so that every experiment starts with the same deterministic dataset:

* 20 users
* 200 orders
* Fixed random seed

## Identical Environment on Two Devices

For reproducible experiments, both devices should use:

1. The same project version
2. The same `.env` file
3. The same Docker image versions
4. The same infrastructure image versions
5. Equivalent Docker Desktop CPU and memory allocations

Since the application and autoscaler images are pre-built, testers only need the project folder and a copy of `.env`.

Docker will pull the pinned images automatically if they are not already cached locally.

### Verify the Environment

On Linux/macOS or Git Bash:

```bash
./scripts/verify-env.sh
```

On Windows PowerShell, use the equivalent `docker image inspect` commands if the Bash script cannot be executed.

The following should match between devices:

* Docker image IDs
* `.env` SHA-256
* Application OS version
* Node.js version
* Infrastructure image versions

## Rebuilding the Images

**Maintainers only.**

If the application or autoscaler source code changes, rebuild and push the images with a new version tag.

For the current `1.0.0` release:

```bash
./scripts/build.sh all

docker push vipusa/research-common-app:1.0.0
docker push vipusa/research-autoscaler:1.0.0
```

If the source changes after `1.0.0`, use a new image tag rather than silently replacing the existing image.

For example:

```text
vipusa/research-common-app:1.0.1
vipusa/research-autoscaler:1.0.1
```

Then update `.env` accordingly.

## Resource Allocation

Resource limits are controlled through `.env`.

Do not hard-code CPU or memory limits in the Compose files unless there is a research-specific reason to do so.

| Component         | CPUs |  Memory | Notes                                       |
| ----------------- | ---: | ------: | ------------------------------------------- |
| App instance      |  0.5 |  512 MB | `APP_ALLOCATED_CORES` must equal `APP_CPUS` |
| PostgreSQL        |  1.0 | 1024 MB | Fixed PostgreSQL configuration              |
| Nginx / OpenResty |  0.5 |  256 MB |                                             |
| Autoscaler        | 0.25 |  128 MB | System B only                               |

### Container Runtime Versions

The current images use:

* Alpine Linux 3.20
* Node.js 20.18.1
* PostgreSQL 16.4
* Nginx 1.27.2

## Output Data

Each experiment produces per-request CSV files under:

```text
system-*/experiment_logs/<EXPERIMENT_ID>/request-instance-N.csv
```

Each CSV contains **29 columns**.

There is one CSV file per backend container. Multiple backend processes do not write to the same CSV file.

### Experiment Metadata

The application reads experiment metadata from HTTP request headers.

The load balancer sets the instance-related header, while the test tool (`k6`) provides the experiment-related headers.

| Header               | Source            | Meaning                                                          |
| -------------------- | ----------------- | ---------------------------------------------------------------- |
| `x-instance-count`   | Nginx / OpenResty | Number of backends currently available in the load-balancer pool |
| `x-system-type`      | k6                | `a` or `b`                                                       |
| `x-traffic-pattern`  | k6                | Traffic pattern, e.g. `steady`, `burst`, or `ramp`               |
| `x-workload-type`    | k6                | Workload profile name                                            |
| `x-endpoint-group`   | k6                | Endpoint group label                                             |
| `x-test-tool`        | k6                | Test tool used for the experiment                                |
| `x-experiment-id`    | k6                | Experiment ID matching the folder under `experiment_logs/`       |
| `x-concurrent-users` | k6                | Number of virtual users (VUs)                                    |

For `x-instance-count`:

* System A reports `3`
* System B reports the current number of backends in the active load-balancer pool

Missing metadata headers use default values:

* String fields → `unknown`
* `x-concurrent-users` → `0`

This ensures that every CSV row contains a value and avoids sparse feature columns.

## Fairness and Reproducibility

Host resources can affect the experimental results. Two devices should only be compared when both can provide the required container resources simultaneously.

### Maximum System B Allocation

At peak scaling, System B can run:

```text
5 app instances × 0.5 CPU
+ PostgreSQL      × 1.0 CPU
+ OpenResty       × 0.5 CPU
+ Autoscaler      × 0.25 CPU
--------------------------------
= 4.25 CPUs
```

Therefore, each test device must have enough available CPU and memory for the complete workload.

### Experimental Rules

* Run only **one system at a time** because both systems use host port `3000`.
* Use the same `.env` configuration on both devices.
* Use the same Docker image versions.
* Start each experiment with the same database state.
* Keep Docker Desktop CPU and memory allocations equivalent on both devices.
* Do not run unrelated CPU- or memory-intensive workloads during experiments.

### Docker Desktop

On Windows and macOS, Docker containers run inside a Docker Desktop virtual machine.

For reproducible experiments, configure Docker Desktop with equivalent CPU and memory allocations on both devices.
