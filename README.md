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

### Moving Experiment Logs

To move the logs for a finished experiment, run the following from the project root (example: experiment 5 on System A):

```powershell
.\Move-ExperimentLogs.ps1 -Experiment 5 -System a
```

---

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


## Endpoints and Workload Classification

The application exposes six experimental endpoints grouped into three workload-complexity levels.

| Group    | ID | Method | Endpoint                       | Complexity | Workload characteristics                                      |
| -------- | -- | ------ | ------------------------------ | ---------: | ------------------------------------------------------------- |
| Light    | L1 | GET    | `/api/users/:id`               |          1 | Single primary-key lookup on `users`                          |
| Light    | L2 | GET    | `/api/orders/:id`              |          1 | Single primary-key lookup on `orders`                         |
| Moderate | M1 | POST   | `/api/orders`                  |          2 | User validation + order insertion inside a transaction        |
| Moderate | M2 | PATCH  | `/api/orders/:id/status`       |          2 | Row lock + conditional update inside a transaction            |
| Heavy    | H1 | GET    | `/api/reports/user-orders`     |          3 | `users`–`orders` join with multiple aggregations and grouping |
| Heavy    | H2 | GET    | `/api/analytics/order-summary` |          3 | CTE-based aggregation over the `orders` table                 |

### L1 — Get User

```http
GET /api/users/:id
```

Performs a single primary-key lookup on the `users` table.

```sql
SELECT id, name, email, created_at, updated_at
FROM users
WHERE id = $1;
```

**Characteristics:**

* 1 database query
* Read-only
* No transaction
* No join
* Primary-key lookup
* Complexity score: `1`

---

### L2 — Get Order

```http
GET /api/orders/:id
```

Performs a single primary-key lookup on the `orders` table.

```sql
SELECT id, user_id, amount, status, created_at, updated_at
FROM orders
WHERE id = $1;
```

**Characteristics:**

* 1 database query
* Read-only
* No transaction
* No join
* Primary-key lookup
* Complexity score: `1`

L1 and L2 use the same basic query mechanism but operate on different tables. This provides two light-workload profiles for evaluating whether table-specific characteristics produce measurable latency differences.

---

### M1 — Create Order

```http
POST /api/orders
```

Creates a new order after explicitly checking that the referenced user exists.

The operation is executed inside a database transaction:

1. `BEGIN`
2. Verify the user exists
3. Insert the order
4. `COMMIT`

**Characteristics:**

* 2 application-level database queries
* Write operation
* Transaction
* User existence validation
* Primary-key and foreign-key-related index updates
* Complexity score: `2`

The endpoint therefore represents a moderate write workload rather than a simple read.

---

### M2 — Update Order Status

```http
PATCH /api/orders/:id/status
```

Updates an order's status using a transaction and row-level locking.

The operation is:

1. `BEGIN`
2. `SELECT ... FOR UPDATE`
3. Validate the requested status transition
4. `UPDATE`
5. `COMMIT`

**Characteristics:**

* 2 application-level database queries
* Write operation
* Transaction
* Row-level locking
* Potential lock contention under concurrent access
* Complexity score: `2`

When multiple virtual users target the same order, requests can contend for the same row lock. This makes M2 a distinct moderate-workload profile from M1.

---

### H1 — User Order Report

```http
GET /api/reports/user-orders
```

Generates an aggregated report by joining `users` and `orders`.

The query performs:

* `LEFT JOIN`
* `GROUP BY`
* `COUNT`
* `SUM`
* `AVG`
* `MAX`
* Conditional counts using `FILTER`
* Sorting by total spending
* Pagination using `LIMIT` and `OFFSET`

**Characteristics:**

* 1 complex database query
* Read-only
* Join
* Multiple aggregation functions
* Grouping
* Sorting
* Complexity score: `3`

H1 represents a complex analytical read workload whose execution cost can increase with the amount of data processed.

---

### H2 — Order Summary

```http
GET /api/analytics/order-summary
```

Generates an analytical summary of the `orders` table using a single SQL statement containing multiple Common Table Expressions (CTEs).

The query calculates:

* Total order count
* Total revenue
* Average order value
* Minimum order value
* Maximum order value
* Order counts by status
* Revenue by status
* Daily order counts
* Daily revenue for the previous 30 days

**Characteristics:**

* 1 SQL statement
* Multiple CTEs
* Multiple aggregation operations
* Grouping
* Date filtering
* JSON aggregation
* Read-only
* Complexity score: `3`

> **Implementation note:** H2 currently uses one SQL statement with CTEs. It does **not** execute three separate queries with `Promise.all()`. The endpoint should therefore be described as a multi-stage analytical SQL workload rather than a three-query parallel workload.

---

## Experimental Protocol

The experimental protocol evaluates the two systems using the same application endpoints and controlled k6 workload patterns.

System A is evaluated using experiments `EXP_01`–`EXP_23`.

The endpoint-level experiments first evaluate each workload independently and then evaluate combined workloads.

### Endpoint-Level Experiments

| Experiment | Endpoint | Pattern | VU Profile                | Duration | Target P95 | Target Error Rate |
| ---------- | -------- | ------- | ------------------------- | -------: | ---------: | ----------------: |
| EXP_01     | L1       | Steady  | 50 constant               |   10 min |   < 500 ms |              < 1% |
| EXP_02     | L2       | Steady  | 50 constant               |   10 min |   < 500 ms |              < 1% |
| EXP_03     | M1       | Steady  | 50 constant               |   10 min |   < 800 ms |              < 1% |
| EXP_04     | M2       | Steady  | 50 constant               |   10 min |   < 800 ms |              < 1% |
| EXP_05     | H1       | Steady  | 50 constant               |   10 min |  < 2000 ms |              < 1% |
| EXP_06     | H2       | Steady  | 50 constant               |   10 min |  < 2000 ms |              < 1% |
| EXP_07     | L1       | Peak    | Ramp 50 → 300             |   10 min |  < 1000 ms |              < 5% |
| EXP_08     | L2       | Peak    | Ramp 50 → 300             |   10 min |  < 1000 ms |              < 5% |
| EXP_09     | M1       | Peak    | Ramp 50 → 300             |   10 min |  < 1500 ms |              < 5% |
| EXP_10     | M2       | Peak    | Ramp 50 → 300             |   10 min |  < 1500 ms |              < 5% |
| EXP_11     | H1       | Peak    | Ramp 50 → 300             |   10 min |  < 3000 ms |              < 5% |
| EXP_12     | H2       | Peak    | Ramp 50 → 300             |   10 min |  < 3000 ms |              < 5% |
| EXP_13     | L1       | Burst   | 50 → 500 spike → 500 hold |    5 min |  < 2000 ms |             < 10% |
| EXP_14     | L2       | Burst   | 50 → 500 spike → 500 hold |    5 min |  < 2000 ms |             < 10% |
| EXP_15     | M1       | Burst   | 50 → 500 spike → 500 hold |    5 min |  < 3000 ms |             < 10% |
| EXP_16     | M2       | Burst   | 50 → 500 spike → 500 hold |    5 min |  < 3000 ms |             < 10% |
| EXP_17     | H1       | Burst   | 50 → 500 spike → 500 hold |    5 min |  < 5000 ms |             < 10% |
| EXP_18     | H2       | Burst   | 50 → 500 spike → 500 hold |    5 min |  < 5000 ms |             < 10% |

For burst experiments:

* Initial load: 50 VUs for 30 seconds
* Spike: increase to the target VU count over the spike stage
* Hold: maintain the target load for approximately 4 minutes
* Total duration: 5 minutes

### Combined Workload Experiments

The final five experiments evaluate all six endpoints together.

| Experiment | Workload | Pattern       | VU Profile / Stages          | Duration | Target P95 | Target Error Rate |
| ---------- | -------- | ------------- | ---------------------------- | -------: | ---------: | ----------------: |
| EXP_19     | All      | Steady        | 100 constant                 |   10 min |  < 3000 ms |              < 1% |
| EXP_20     | All      | Peak          | Ramp 100 → 500               |   10 min |  < 4000 ms |              < 5% |
| EXP_21     | All      | Burst         | 100 → 1000 spike → 1000 hold |    5 min |  < 6000 ms |             < 20% |
| EXP_22     | All      | Mixed Dynamic | 7-stage mixed workload       |   15 min |  < 4000 ms |              < 5% |
| EXP_23     | All      | Mixed Stress  | 7-stage stress workload      |   15 min |  < 8000 ms |             < 30% |

### EXP_22 — Mixed Dynamic

The workload follows these stages:

```text
50 → 200        2 min
hold 200        3 min
200 → 700       2 min
hold 700        2 min
700 → 150       2 min
hold 150        2 min
150 → 400       2 min
```

Total duration: **15 minutes**

### EXP_23 — Mixed Stress

The workload follows these stages:

```text
ramp → 300      1 min
hold 300        2 min
300 → 800       2 min
hold 800        2 min
800 → 1200      2 min
hold 1200       3 min
1200 → 100      3 min
```

Total duration: **15 minutes**

## Experimental Comparison

The same endpoint definitions and workload profiles are used when comparing System A and System B.

This allows the experiment to isolate the effect of the load-balancing and scaling strategy while keeping the following factors consistent:

* Application implementation
* Database schema and initial dataset
* Endpoint workload
* k6 workload pattern
* Container resource limits
* Infrastructure image versions
* Experiment duration
* Request metadata

System A provides the **static round-robin baseline** with three fixed backend instances.

System B provides the **reactive baseline** with a dynamic backend pool controlled by CPU-based autoscaling.

The experimental comparison therefore focuses on whether dynamic reactive scaling changes observed web-application performance under the same workload conditions.


## Running an Individual k6 Experiment (Windows PowerShell)

Run the following commands from the `load-tests` directory. The `load-tests/.env` file controls the target system, API URL, test tool, experiment script, experiment title, and results directory.

### 1. Configure `load-tests/.env`

Set the values for the experiment you want to run:

```env
# Experiment configuration
EXP=Exp_04
TITLE=Steady_M2

# Target system and API
SYSTEM_TYPE=system-b
BASE_URL=http://localhost:3000
TEST_TOOL=k6

# Results
RESULTS_DIR=results
JSON_GZIP=false

# Cool-down (used by run.ps1 when running all experiments)
COOLDOWN_SECONDS=120
```

For System A, set `SYSTEM_TYPE=system-a`. For System B, set `SYSTEM_TYPE=system-b`.

`EXP` selects the JavaScript test script (for example, `Exp_04.js`). `TITLE` is used in the k6 test tag and output filenames. Keep the title consistent with the workload implemented in the selected script; changing `TITLE` does not change the script's workload.

### 2. Run the experiment

Execute this reusable PowerShell command from `load-tests`:

```powershell
# Load settings from .env into this PowerShell process
Get-Content .env | ForEach-Object {
    $line = $_.Trim()

    if ($line -and -not $line.StartsWith('#') -and $line -match '^([^=]+)=(.*)$') {
        $key = $matches[1].Trim()
        $value = $matches[2].Trim()
        [Environment]::SetEnvironmentVariable($key, $value, 'Process')
    }
}

# Validate required settings
if (-not $env:EXP -or -not $env:TITLE -or -not $env:SYSTEM_TYPE -or
    -not $env:BASE_URL -or -not $env:TEST_TOOL -or -not $env:RESULTS_DIR) {
    throw "Missing required setting in load-tests/.env"
}

# Create the configured results directory if it does not exist
New-Item -ItemType Directory -Force -Path $env:RESULTS_DIR | Out-Null

# Build a consistent name for the experiment outputs
$TestName = "$($env:SYSTEM_TYPE)_$($env:EXP)_$($env:TITLE)"

# Run k6 and save raw metrics and the summary in RESULTS_DIR
k6 run `
    -e SYSTEM_TYPE=$env:SYSTEM_TYPE `
    -e BASE_URL=$env:BASE_URL `
    -e TEST_TOOL=$env:TEST_TOOL `
    --tag test_title="$TestName" `
    --out json="$($env:RESULTS_DIR)/${TestName}_metrics.json" `
    --summary-export="$($env:RESULTS_DIR)/${TestName}_summary.json" `
    "$($env:EXP).js"
```

### 3. Example output

With `SYSTEM_TYPE=system-b`, `EXP=Exp_04`, `TITLE=Steady_M2`, and `RESULTS_DIR=results`, the files are saved as:

```text
load-tests/
├── .env
├── Exp_04.js
└── results/
    ├── system-b_Exp_04_Steady_M2_metrics.json
    └── system-b_Exp_04_Steady_M2_summary.json
```

To run another experiment, update only `EXP` and `TITLE` in `load-tests/.env` (and `SYSTEM_TYPE` if switching systems), then run the same PowerShell command again. The command automatically uses the configured `RESULTS_DIR`, so changing that value redirects both output files.

> **Note:** This manual command writes raw JSON output. `JSON_GZIP` and `COOLDOWN_SECONDS` are settings used by `run.ps1`; they do not affect this individual manual run.