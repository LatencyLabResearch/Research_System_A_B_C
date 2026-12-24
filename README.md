# A Proactive Machine Learning Framework for Real-Time Web Application Performance Optimization

This repository contains the experimental implementation of a software engineering research project investigating whether request-level latency prediction can support real-time request routing and resource management in web applications.

The framework compares three containerized architectures: a static round-robin baseline (System A), a CPU-based reactive autoscaling baseline (System B), and a machine learning-assisted architecture (System C). The systems use a common REST API, PostgreSQL database schema, endpoint-complexity taxonomy and controlled k6 workload profiles to support comparative evaluation.

**Current research repository:** [LatencyLabResearch/Research_System_A_B_C](https://github.com/LatencyLabResearch/Research_System_A_B_C)

## Contents

1. [Research Overview](#1-research-overview)
2. [Research Objectives](#2-research-objectives)
3. [System Architecture](#3-system-architecture)
4. [Project Directory Structure](#4-project-directory-structure)
5. [Technologies and Prerequisites](#5-technologies-and-prerequisites)
6. [Docker Images and Configuration](#6-docker-images-and-configuration)
7. [Resource Allocation](#7-resource-allocation)
8. [Database Configuration and Initialization](#8-database-configuration-and-initialization)
9. [Running the Systems](#9-running-the-systems)
10. [Endpoints and Workload Classification](#10-endpoints-and-workload-classification)
11. [Experimental Methodology](#11-experimental-methodology)
12. [Running k6 Experiments](#12-running-k6-experiments)
13. [Telemetry and Experimental Outputs](#13-telemetry-and-experimental-outputs)
14. [Data Engineering Pipeline](#14-data-engineering-pipeline)
15. [Exploratory Data Analysis](#15-exploratory-data-analysis)
16. [Machine Learning Development](#16-machine-learning-development)
17. [System C Runtime ML Integration](#17-system-c-runtime-ml-integration)

## 1. Research Overview

Conventional static load balancing distributes incoming requests according to a predefined policy, while reactive autoscaling adjusts available capacity in response to observed resource utilization. Neither approach explicitly uses an estimate of an individual incoming request's latency when deciding how to route that request.

This research investigates a decision-aware machine learning approach that constructs features available before routing, estimates backend response time and uses valid estimates to inform routing and resource-scaling decisions. System C integrates these mechanisms into the request-processing path while retaining conventional fallback routing when a valid prediction cannot be obtained.

The repository is an experimental research testbed rather than a production-certified web application or autoscaling solution.

### Research development history

The research began with earlier implementations of Systems A and B in the `ml-perf-framework-v2` repository:

| Earlier implementation | Purpose | Source |
|---|---|---|
| System A | Initial static load-balancing implementation | [system-a branch](https://github.com/LatencyLabResearch/ml-perf-framework-v2/tree/system-a) |
| System B | Initial reactive load-balancing and scaling implementation | [system-b branch](https://github.com/LatencyLabResearch/ml-perf-framework-v2/tree/system-b) |

These prototypes were developed before all of the environment variables and experimental controls used in the later research framework had been established. They supported the initial implementation and investigation of the static and reactive approaches. The earlier configurations should not be assumed to be identical to the controlled configurations used in the final evaluation.

The research subsequently progressed to the current [System A/B/C repository](https://github.com/LatencyLabResearch/Research_System_A_B_C). The later framework standardized common deployment configuration, resource limits, database initialization, workload definitions, telemetry collection and experimental procedures as practicable. Data collected from the controlled baseline implementation supported model development, after which System C was integrated and evaluated alongside both baseline architectures.

The earlier branches are retained as references to the development history; they are not substitutes for the current configurations used to interpret the final three-system experiments.

## 2. Research Objectives

- Implement comparable static, reactive and prediction-assisted web application architectures.
- Collect request-level and system telemetry under controlled workload conditions.
- Construct analytical datasets and investigate features relevant to backend response time.
- Develop and evaluate regression models for request-level latency prediction using information available before routing.
- Integrate a selected model into the live request-processing path.
- Investigate how prediction-assisted routing and prediction-informed scaling behave relative to the baseline systems under selected workloads.
- Evaluate predictive accuracy, prediction availability, decision-path latency, client and backend performance, and resource-management behaviour as distinct aspects of the framework.

## 3. System Architecture

All three architectures expose the same six experimental REST API endpoints through a gateway on host port `3000`.

| Component | System A | System B | System C |
|---|---|---|---|
| Architecture | Static baseline | Reactive baseline | Prediction-assisted |
| Gateway | Nginx | OpenResty + Lua | OpenResty + Lua |
| Routing policy | Static round-robin | Round-robin over a dynamic pool | Round-robin or least-inflight, selected using a valid latency estimate |
| Backend capacity | 3 fixed instances | 2–5 instances | 2–5 instances |
| Scaling | None | CPU-based reactive autoscaling | Prediction-informed scaling |
| ML inference | None | None | XGBoost latency estimator |
| Database | PostgreSQL | PostgreSQL | PostgreSQL |
| Gateway URL | `http://localhost:3000` | `http://localhost:3000` | `http://localhost:3000` |

### System A — Static baseline

Nginx distributes incoming requests among three fixed Node.js backend instances using round-robin routing. All three backends connect to the system's PostgreSQL service. No autoscaler or machine learning model is involved.

### System B — Reactive baseline

OpenResty and Lua maintain a dynamic pool of backend instances and distribute requests using round-robin routing. Two backends are initially active; the CPU-based autoscaler can activate or deactivate three additional standby containers. Requests continue to use the common PostgreSQL service.

### System C — Prediction-assisted framework

OpenResty constructs pre-routing features using the incoming request and a configured reference-backend telemetry snapshot. A separate inference service estimates backend response time. When a valid estimate is available, the configured routing threshold determines whether round-robin or least-inflight routing is selected. The scaling controller consumes aggregated valid predictions to inform changes in backend capacity.

If valid inference is unavailable, the gateway falls back to conventional routing, subject to backend availability and health checks. The architecture includes inference admission control, a deadline and circuit-breaker behaviour to limit interference from unsuccessful inference operations. Section 17 describes the integrated control logic.

## 4. Project Directory Structure

The existing application and baseline deployment structure is shown below, extended with the System C and load-test directories. The listing focuses on established application and deployment locations rather than asserting an exhaustive inventory of every later research script or archived artifact.

```text
Research_System_A_B_C/             # Local checkout may be named ml-framework-V3
├── .env                           # Local deployment configuration
├── common/
│   ├── app/                       # Shared backend application
│   │   ├── Dockerfile
│   │   ├── package.json
│   │   ├── package-lock.json
│   │   └── src/
│   │       ├── config/
│   │       ├── database/
│   │       ├── middleware/
│   │       ├── routes/
│   │       └── server/
│   ├── autoscaler/                # CPU-based reactive controller for System B
│   ├── nginx/
│   │   └── common-http.conf
│   └── postgres/
│       └── postgres.yml
├── system-a/
│   ├── docker-compose.yml
│   └── nginx/
│       └── nginx.conf
├── system-b/
│   ├── docker-compose.yml
│   └── nginx/
│       ├── nginx.conf
│       └── lua/
│           ├── balancer.lua
│           ├── pool_update.lua
│           └── instance_count.lua
├── system-c/                      # Prediction-assisted deployment and integration
├── load-tests/                    # k6 workload scripts and local configuration
└── scripts/                       # Deployment and environment helpers
```

The research materials also include data ingestion and processing code, exploratory analysis and model training scripts, fitted model artifacts, runtime feature mapping, inference and scaling code, and experimental evaluation utilities. Large datasets, fitted models and archived result files may be distributed separately; do not assume that all research artifacts are tracked in Git.

## 5. Technologies and Prerequisites

| Technology | Purpose |
|---|---|
| Node.js and Express.js | Shared application, REST API and backend telemetry |
| PostgreSQL | Relational data storage and transaction processing |
| Nginx | Static gateway in System A |
| OpenResty and Lua | Dynamic backend pool management and pre-routing decisions in Systems B and C |
| Docker and Docker Compose | Container deployment and resource configuration |
| k6 and JavaScript | Controlled workload generation and client-side measurements |
| Python | Data analysis, model development, inference and evaluation |
| PySpark and Apache Parquet | Data engineering and analytical dataset storage |
| scikit-learn and XGBoost | Preprocessing, regression models and evaluation |
| Windows PowerShell and Ubuntu/WSL2 | Experimental execution and development environments |

Install Docker with the Compose plugin, k6, and the relevant Python dependencies for the analytical or inference workflow. System C also requires the matching fitted model artifact, feature contract and inference dependencies.

The final experiments used Docker Desktop with WSL2 on a Windows host, and k6 was executed from Windows PowerShell on the same host. For comparable reproduction, record the host specifications, Docker engine allocations, image versions, effective deployment configuration and source revision. Avoid unrelated resource-intensive activity while experiments are running.

## 6. Docker Images and Configuration

### Shared application and reactive autoscaler images

The original baseline deployment references the following prebuilt images:

```text
vipusa/research-common-app:1.0.0
vipusa/research-autoscaler:1.0.0
```

The original Compose definitions use pinned images and `pull_policy: missing`; when the required image is not available locally, Docker can pull it from the configured registry. Confirm that the tags in the current `.env` and effective Compose configuration match the archived experimental profile. System C also requires its inference and prediction-informed scaling components; the baseline autoscaler image alone is not sufficient to reproduce System C.

### Configuration management

Use the root `.env` file and the applicable experiment profile to control image tags, resource allocations, database settings and other shared deployment parameters. Relevant resource controls include `APP_CPUS`, `APP_MEM`, `PG_CPUS`, `PG_MEM`, `LB_CPUS`, `LB_MEM`, `AUTOSCALER_CPUS`, `AUTOSCALER_MEM`, `C_INFERENCE_CPUS` and `C_INFERENCE_MEM`. Use the corresponding Compose file for each system. The k6 scripts use a separate configuration under `load-tests/`.

Check the effective configuration before starting each architecture:

```bash
docker compose --env-file ../.env config --services
docker compose --env-file ../.env config
```

Run these commands from the selected system directory. Do not publish the output of the second command if it contains credentials. Keep real database passwords and other secrets out of public repository documentation.

### Rebuilding images

Maintainers should rebuild affected images when their source changes and use a new version tag rather than silently overwriting an archived experimental image.

The baseline helper and original release tags are documented as follows for reference:

```bash
./scripts/build.sh all
# Push only a newly built/tagged release to a registry you maintain.
```

For a new release, update the configured image tags and record the image IDs or digests alongside the experiment. Use the actual System C build and model configuration from the checked-out revision for its additional services.

### Original baseline runtime versions

- Alpine Linux 3.20
- Node.js 20.18.1
- PostgreSQL 16.4
- Nginx 1.27.2

These are the versions recorded in the original baseline README. Verify effective versions for each evaluated source revision, including the OpenResty and Python inference environments, rather than assuming all later images have identical version numbers.

## 7. Resource Allocation

The following container resource allocations were used in the final experimental profiles.

| Component | CPU allocation | Memory allocation | Applies to |
|---|---:|---:|---|
| Backend application (per instance) | 0.5 | 512 MB | A, B, C |
| PostgreSQL | 1.0 | 1,024 MB | A, B, C |
| Nginx / OpenResty | 0.5 | 256 MB | A, B, C |
| Autoscaler | 0.25 | 128 MB | B, C |
| Inference service | 2.0 | 512 MB | C |

The app's `APP_ALLOCATED_CORES` setting must be consistent with `APP_CPUS`. The final System C profiles override the default inference CPU allocation through `C_INFERENCE_CPUS`; verify the effective value rather than relying on the Compose default.

| Architecture | Maximum active backends | Sum of configured CPU limits |
|---|---:|---:|
| System A | 3 | 3.00 |
| System B | 5 | 4.25 |
| System C | 5 | 6.25 |

These totals are sums of container limits, not measurements of actual CPU utilization or total infrastructure cost. Ensure the host and container runtime can support the selected architecture at maximum backend capacity, alongside the load generator and runtime overhead. System C has additional inference resource requirements; the architectures do not have identical aggregate resource budgets.

## 8. Database Configuration and Initialization

Each architecture uses a PostgreSQL service shared by its backend instances. The schema, seed procedure and application-level connection pool configuration are common to the experimental application.

The fresh databases used in the final repeated experiments were initialized with:

- 20 users.
- 10,000 orders.
- Deterministic initial data generation.

The first 200 order IDs were used by applicable workload requests; this does not mean that the database contains only 200 orders.

The application-level connection pool is configured with `APP_DB_POOL_SIZE=10` per backend instance. PostgreSQL's configured connection limit is 100. Verify the initial table counts, database target and pool settings before each run, and record the initial state with the other trial artifacts.

A fresh isolated database can be prepared for each run using the established trial procedure. Removing a Compose volume is another way to reset a disposable development database when the application seed procedure is configured appropriately. **Do not remove a database volume containing data that must be retained.** Check the seed counts after initialization rather than assuming that a clean volume guarantees the final experimental dataset.

## 9. Running the Systems

### Common setup

Clone the current repository and enter its root directory:

```bash
git clone https://github.com/LatencyLabResearch/Research_System_A_B_C.git
cd Research_System_A_B_C
```

Prepare the corresponding local `.env` and research artifacts before running the selected architecture. The earlier v2 branches are historical implementations and should not be used interchangeably with the current deployment.

The following baseline commands can be used in Windows PowerShell or Ubuntu/WSL2 with Docker Compose installed. Execute only one architecture at a time, because all three gateways bind host port `3000`. Confirm that the intended database reset and deployment profile are selected before running destructive commands.

### System A

System A uses three fixed backend instances.

```powershell
cd system-a
docker compose --env-file ../.env up -d --wait
docker compose --env-file ../.env ps
```

The expected services include PostgreSQL, `instance1`, `instance2`, `instance3` and Nginx.

### System B

System B initially runs two backend instances, with instances 3–5 reserved for autoscaling. The original baseline procedure creates standby containers without starting them:

```powershell
cd system-b
docker compose --env-file ../.env create instance3 instance4 instance5
docker compose --env-file ../.env up -d --wait postgres instance1 instance2 nginx autoscaler
docker compose --env-file ../.env ps -a
```

A normal unqualified `docker compose up` may start all five backend services, bypassing the intended initial capacity. Verify that two backends are initially active and that the reactive controller can manage the standby containers.

### System C

Use Ubuntu/WSL2 with Docker Desktop integration and the System C research profile. From the repository root:

```bash
cd system-c
docker compose --env-file ../.env config --services
docker compose --env-file ../.env config
```

Before startup:

1. Make the frozen model, runtime feature contract, adapter and feature mapping available at the paths required by the Compose configuration.
2. Select the experimental inference mode and enable the intended routing and scaling features. The integrated experimental configuration uses `C_INFERENCE_MODE=reference_backend_experimental` with the routing and scaling controls enabled (`C_ROUTING_ENABLED=1`, `C_SCALING_ENABLED=1`). Verify the values in the actual experiment profile.
3. Prepare the fresh database and standby backend containers using the procedure for the checked-out revision.
4. Start the always-on PostgreSQL, gateway, two base backends, inference service and prediction-informed scaling controller, using their actual service names from `docker compose config --services`. Do not start the entire standby pool as active capacity.
5. Verify service health, the initial active pool, the inference endpoint/socket, model loading and decision-log output before initiating a measured k6 execution.

```bash
docker compose --env-file ../.env ps -a
docker compose --env-file ../.env logs --tail 50
```

System C's exact startup command is intentionally dependent on the service names, profiles, mount paths and artifacts of the checked-out revision. The generic verification commands above do not replace the controlled trial launcher.

### Stop the selected system

From the corresponding system directory:

```powershell
docker compose --env-file ../.env down
```

To reset a **disposable** database volume only after preserving required experiment outputs:

```powershell
docker compose --env-file ../.env down -v
```

The `-v` option removes Compose-managed named and anonymous volumes, including the database volume where applicable. Use it only for a deliberate reset. Verify the next run's database state before load generation.

### Environment checks

The original environment verification helper can be run from the project root on Linux, WSL2 or Git Bash:

```bash
./scripts/verify-env.sh
```

If using PowerShell, inspect the corresponding image IDs and effective Compose configuration with Docker commands. Where applicable, verify source revision, `.env` hash, container resource limits, application and infrastructure versions, and the selected System C model hash. Preserve these checks with each run.

## 10. Endpoints and Workload Classification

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

## 11. Experimental Methodology

The experimental programme distinguishes the controlled baseline workload collection used for model development from the selected three-system operational evaluation.

### Baseline experimental programme

The controlled System A and System B implementations were evaluated using the 23-scenario protocol below. Experiments 01–18 exercise individual endpoints; Experiments 19–23 exercise the combined endpoint set.

The workload durations, virtual-user targets and k6 thresholds are **configured experimental criteria**, not measured results or guarantees that every execution passed. Workload scripts define the actual start values and stage targets.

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
100 → 300      1 min
hold 300        2 min
300 → 800       2 min
hold 800        2 min
800 → 1200      2 min
hold 1200       3 min
1200 → 100      3 min
```

Total duration: **15 minutes**

For combined workloads, the configured endpoint selection distribution is 30% each for L1 and L2, 15% each for M1 and M2, and 5% each for H1 and H2.

### Machine learning development and integration

Baseline telemetry from Systems A and B supported data engineering, exploratory analysis and machine learning development. Both within-experiment and unseen-experiment partitions were investigated. The selected combined unseen-experiment model was subsequently integrated into System C, with request-level latency prediction performed before request routing.

### Final three-system evaluation

The final comparison is restricted to EXP_19 (steady), EXP_20 (peak) and EXP_21 (burst). One retained run per system and workload constituted the original nine-run comparison. A supplementary System C EXP_19 replication and 17 additional executions extended the comparison to three trials per system–workload combination.

| Experiment | Workload profile | System A | System B | System C | Retained runs |
|---|---|---:|---:|---:|---:|
| EXP_19 | 100 VUs, steady, 10 min | 3 | 3 | 3 | 9 |
| EXP_20 | Ramp to 500 VUs, 10 min | 3 | 3 | 3 | 9 |
| EXP_21 | Burst to 1,000 VUs, 5 min | 3 | 3 | 3 | 9 |
| **Total** | | **9** | **9** | **9** | **27** |

The 27 runs include the original nine and the supplementary System C EXP_19 run. They are not 27 runs in addition to those earlier executions. The original 23-scenario baseline programme is distinct from this selected final evaluation.

### Experimental controls

For corresponding workloads, preserve the application implementation, endpoint definitions, database schema and initial state, workload scripts, experiment metadata and the documented deployment resource profile. Run the architectures sequentially, assign unique trial identifiers and archive the relevant configuration and measurements. Randomized endpoint selection and closed-loop k6 workloads mean that identical profiles do not guarantee identical request sequences or achieved request counts.

Retain the original single-trial comparison separately from repeated trial-level descriptive summaries. Do not discard a retained run solely because it exceeded a configured k6 threshold.

## 12. Running k6 Experiments

Run the following commands from the `load-tests` directory. The `load-tests/.env` file controls the target system, API URL, test tool, experiment script, experiment title, and results directory.

### Configure `load-tests/.env`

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

For System A, set `SYSTEM_TYPE=system-a`. For System B, set `SYSTEM_TYPE=system-b`. For System C, set `SYSTEM_TYPE=system-c`.

`EXP` selects the JavaScript test script (for example, `Exp_04.js`). `TITLE` is used in the k6 test tag and output filenames. Keep the title consistent with the workload implemented in the selected script; changing `TITLE` does not change the script's workload.

### Run the experiment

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

### Example output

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

### Example: System C combined peak workload

From the repository root, after the integrated experimental configuration is healthy:

```bash
k6 run -e SYSTEM_TYPE=system-c -e BASE_URL=http://localhost:3000 --summary-export=k6_summary.json load-tests/Exp_20.js
```

This is an illustrative invocation, not the complete archived trial launcher. Give each trial a unique output directory and preserve all relevant logs and configurations.

## 13. Telemetry and Experimental Outputs

Each experiment produces per-request CSV files under:

```text
system-*/experiment_logs/<EXPERIMENT_ID>/request-instance-N.csv
```

The original baseline request-log schema contains **29 columns**. Verify the schema for the source revision before parsing later logs; the runtime decision records are a separate data source.

There is one CSV file per backend container. Multiple backend processes do not write to the same CSV file.

### Experiment Metadata

The application reads experiment metadata from HTTP request headers.

The load balancer sets the instance-related header, while the test tool (`k6`) provides the experiment-related headers. The gateway and application may normalize system labels; check the stored values when ingesting data.

| Header               | Source            | Meaning                                                          |
| -------------------- | ----------------- | ---------------------------------------------------------------- |
| `x-instance-count`   | Nginx / OpenResty | Number of backends currently available in the load-balancer pool |
| `x-system-type`      | k6                | Target architecture (A, B or C; check the recorded label)                                                       |
| `x-traffic-pattern`  | k6                | Traffic pattern, e.g. `steady`, `burst`, or `ramp`               |
| `x-workload-type`    | k6                | Workload profile name                                            |
| `x-endpoint-group`   | k6                | Endpoint group label                                             |
| `x-test-tool`        | k6                | Test tool used for the experiment                                |
| `x-experiment-id`    | k6                | Experiment ID matching the folder under `experiment_logs/`       |
| `x-concurrent-users` | k6                | Virtual-user identifier in the baseline scripts (`__VU`), not measured instantaneous concurrency                                    |

For `x-instance-count`:

* System A reports `3`
* Systems B and C use a dynamic backend pool; verify the active-instance value recorded by the gateway for each request.

Missing metadata headers use default values:

* String fields → `unknown`
* `x-concurrent-users` → `0`

These defaults do not establish that a measurement is available or valid. Do not interpret an unknown or default value as a verified runtime observation. The historical `x-concurrent-users` field must not be treated as an independently measured aggregate concurrency value.

### Moving Experiment Logs

For the original A/B log-moving helper, run the following from the project root (example: experiment 5 on System A):

```powershell
.\Move-ExperimentLogs.ps1 -Experiment 5 -System a
```

### Additional System C records

System C records gateway decisions, prediction availability or failure reasons, the selected routing policy and backend, and runtime inference/decision timings where captured. Autoscaler event records support analysis of capacity changes. Keep these records separate from per-instance backend request logs and k6 client-side summaries.

Use request identifiers to join valid model predictions with measured backend response times where unique corresponding records exist. Requests without a valid prediction or backend observation cannot contribute a matched prediction error. Client-side k6 duration, backend response time and pre-routing decision latency measure different parts of the request path and should not be treated as interchangeable.

For each trial, retain the k6 summary and raw metrics where available, backend logs, initial database state, run metadata, autoscaler records where applicable and System C decision records and evaluation outputs. Archive large result files separately when necessary.

## 14. Data Engineering Pipeline

Telemetry collected under the controlled System A and System B baseline experiments was processed into analytical datasets using a layered approach.

```text
Raw per-instance request CSV logs
          |
          v
Bronze: source ingestion and Parquet storage
          |
          v
Silver: cleaned and standardized request records
          |
          v
Gold / analytical datasets
          |
          +--> Window-level exploratory analysis
          |
          +--> Request-level features and ML partitions
                         |
                         v
                Model training and evaluation
```

| Layer | Purpose |
|---|---|
| Bronze | Ingest original per-instance request records, preserve source provenance and write Parquet data |
| Silver | Standardize data types and schemas, clean invalid records, and organize request-level telemetry |
| Gold / analytical datasets | Construct analytical features, time-window aggregates where applicable, and model-ready request-level representations |

PySpark and Parquet were used for the data engineering workflow. The original window-level approach used 10-second windows to investigate future average latency at a 30-second prediction horizon. It was retained for exploratory analysis. The final ML target is the measured response time of an individual backend request (`response_time_ms`), because this corresponds more directly to the decision required before routing each request.

The fitting data originate from Systems A and B. System C runtime observations are used for online evaluation of the integrated framework, not as the source of the original combined A/B model.

## 15. Exploratory Data Analysis

Exploratory analysis examined the relationship between request characteristics, historical performance and runtime resource observations.

The investigation included:

- Window-level and request-level latency distributions and correlation analysis.
- Verification of sampled Pearson correlations against the corresponding full training partitions.
- Functional-dependency analysis of application and workload features.
- Spearman association, correlation ratio and Cramér's V for appropriate variable types.
- Mutual information for feature–target association.
- Feature availability, redundancy and temporal leakage checks.

Historical latency statistics and active connections were examined as potential indicators of runtime conditions. Endpoint identity, request characteristics and other available telemetry were considered alongside system-level features.

Correlation and feature association do not establish causation or prove runtime availability. Inputs must be available at the pre-routing decision point. The arriving request's actual response time and status code are excluded from its own prediction, and historical latency inputs must be derived from earlier observations.

## 16. Machine Learning Development

### Dataset partitioning

The request-level model investigation used six dataset configurations.

| Configuration | Data source | Partitioning strategy |
|---|---|---|
| AW | System A | Within-experiment |
| AU | System A | Unseen-experiment |
| BW | System B | Within-experiment |
| BU | System B | Unseen-experiment |
| CW | Combined System A and B | Within-experiment |
| CU | Combined System A and B | Unseen-experiment |

Within-experiment evaluation partitions each experiment chronologically into training, validation and test segments. Unseen-experiment evaluation instead groups complete experiment scenarios into distinct training, validation and test sets.

For the documented baseline unseen-experiment configuration, the experiment IDs are:

- Training: 01, 02, 04, 05, 07, 08, 10, 11, 13, 14, 16, 17, 19, 20, 21, 22.
- Validation: 03, 09, 15.
- Test: 06, 12, 18, 23.

CW and CU denote combined baseline data from Systems A and B; they do not refer to datasets collected from System C.

### Model development and selection

Candidate regressors included a dummy baseline, linear regression, Random Forest and XGBoost. The model development process compared candidate feature configurations, training sample sizes, feature ablations and hyperparameter configurations.

The preprocessing pipeline used median imputation for numerical features and most-frequent imputation with one-hot encoding for categorical features. Fitted preprocessing must be delivered together with the estimator to reproduce inference.

Candidate evaluation used MAE, RMSE and R², supplemented by high-latency error, cross-system comparison and inference benchmarking. Validation comparisons were conducted within their relevant data partitions. The secondary archived test evaluation was non-independent because the test data had previously been used during development; it is not an untouched confirmatory holdout.

### Frozen System C model

| Property | Configuration |
|---|---|
| Algorithm | XGBoost |
| Dataset configuration | CU (combined A/B, unseen experiment) |
| Training sample | 100,000 records |
| Feature configuration | F3_v2 |
| Number of input features | 15 |
| Target | `response_time_ms` |
| Artifact identifier | `CU__xgboost__T00__100000` |
| Delivery status | `experimental_only` |

The selected artifact was frozen and integrated for experimental evaluation. It did not meet every offline comparison criterion against separate-system references. Its status is therefore experimental rather than production-certified.

Use the delivered `feature_contract.json` (and its runtime contract mapping) as the authority for exact ordered input fields, preprocessing, expected types and artifact identity. Do not infer the model's contractual inputs from all available telemetry columns.

## 17. System C Runtime ML Integration

### Request-processing flow

```text
Incoming HTTP request
        |
        v
OpenResty gateway
        |
        v
Construct pre-routing features
(request context + reference-backend telemetry)
        |
        v
Inference service / fitted XGBoost pipeline
        |
        +--> Valid prediction --> Threshold-based routing policy
        |                         |
        |                         +--> Aggregated predictions --> Scaling controller
        |                         |
        +--> Unavailable prediction --> Round-robin fallback
                                  |
                                  v
                         Select healthy backend
                                      |
                                      v
                           Execute application request
                                      |
                                      v
                           Shared PostgreSQL service
```

The configured reference-backend snapshot is used to construct the latency estimate before forwarding the request. The final backend can differ from the reference backend after the routing decision. The predicted value is an estimate of backend response time, not end-to-end k6 duration.

### Prediction-assisted routing

- If the model provides a valid latency estimate of at least the configured routing threshold, select least-inflight routing.
- Otherwise, select round-robin routing, subject to the availability of healthy backends.
- When the inference service is overloaded, an RPC fails or a prediction cannot be obtained within the applicable runtime control path, conventional routing remains available.

### Prediction-informed scaling

The scaling controller aggregates valid predictions into one-second buckets and examines the recent prediction level and trend over the configured window. A sustained high level with a non-decreasing trend may trigger scale-up, whereas a sustained low level with a non-increasing trend may trigger scale-down. Decisions are subject to prediction sample sufficiency, freshness, coverage, backend health, cooldown and active-instance bounds.

The implemented scale-down policy uses prediction information; it must not be described as a CPU-based scale-down policy. Missing fresh predictions can prevent a prediction-based scale-down decision when traffic stops.

### Runtime configuration

| Parameter | Configured value |
|---|---:|
| Request routing threshold | 300 ms |
| Scaling upper threshold | 400 ms |
| Scaling lower threshold | 150 ms |
| Prediction aggregation window | 10 s |
| Minimum prediction sample count | 20 |
| Scale-up hold duration | 10 s |
| Scale-down hold duration | 30 s |
| Scaling cooldown | 30 s |
| Minimum active backend instances | 2 |
| Maximum active backend instances | 5 |
| RPC timeout setting | 5 ms |
| Pending admission cap | 32 requests |
| Telemetry freshness limit | 5 s |
| Scaling controller interval | 1 s |
| Inference workers | 2 |
| Maximum concurrent inference per worker | 1 |
| Queue capacity per worker | 2 |

The RPC timeout is a configured control setting, not a guarantee of total request-path duration. The inference runtime has two workers with separate limited processing capacity. Use the model artifact and matching runtime feature contract with the adapter and feature mapping supplied for the evaluated configuration.

### Runtime records and verification

Before a measured run, verify model loading, contract compatibility, inference availability, gateway connectivity, initial backend capacity and decision log generation. Use uniquely matched valid prediction–actual pairs for runtime regression evaluation and keep prediction availability relative to incoming gateway decisions separate from match coverage among valid predictions.

The runtime evaluation also separates estimator execution time, RPC and queue timings where available, total pre-routing decision time, measured backend response time and end-to-end client latency. Preserve the raw decisions and relevant event records to support traceability of the applied routing and scaling policies.
