# k6 Experiment Scripts (Exp_01 – Exp_23)

Load-test scripts for the ML framework. Which system is being tested (and where it lives) is set in `.env`, so the scripts never need editing.

## Files

| File | Purpose |
|------|---------|
| `Exp_01.js` – `Exp_23.js` | The experiments (see table below) |
| `config.js` | Reads env values and builds the request headers shared by all scripts |
| `.env` | Settings: `SYSTEM_TYPE`, `BASE_URL`, `TEST_TOOL`, results/cool-down/reset options |
| `run.ps1` | Windows (PowerShell) runner – loads `.env`, creates target directories, runs k6, saves JSON results |

## Directory Structure

All performance metric output is stored outside of the `load-tests` folder inside a dedicated `raw-data` directory:

```text
System_A_B/
├── load-tests/              # Load-test scripts and runner
│   ├── .env
│   ├── run.ps1
│   ├── config.js
│   └── Exp_01.js – Exp_23.js
└── raw-data/                 # Output directory created automatically
    ├── logfiles/             # Detailed log outputs per system and experiment
    │   ├── a/
    │   │   ├── exp1/
    │   │   ├── exp2/
    │   │   └── ...
    │   └── b/
    │       ├── exp1/
    │       ├── exp2/
    │       └── ...
    └── results/              # JSON summary results separate for each system
        ├── a/
        └── b/

```

## Requirements

* [k6](https://grafana.com/docs/k6/latest/set-up/install-k6/) installed (`k6 version` should work)
* The API under test running (default `http://localhost:3000`)
* Database seeded with **20 users (IDs 1–20)** and **200 orders (IDs 1–200)** – the scripts pick random IDs inside these ranges

## Configure `.env`

```env
SYSTEM_TYPE=a                 # Target system identifier ('a' or 'b')
BASE_URL=http://localhost:3000
TEST_TOOL=k6

RAW_DATA_DIR=..\raw-data      # Main raw data directory outside load-tests
JSON_GZIP=false               # true -> raw results saved as .json.gz (smaller)
COOLDOWN_SECONDS=120          # pause between experiments when using "all"

```

To test another system, change `SYSTEM_TYPE` (e.g., `b`) and, if needed, `BASE_URL`. Every request in every experiment then carries that value, and logs are automatically routed to `..\raw-data\logfiles\b\` and `..\raw-data\results\b\`.

## Run

```powershell
cd D:\Research\Research-Development\ml-framework-V3\testscripts
.\run.ps1 01              # runs Exp_01.js
.\run.ps1 Exp_12          # also accepted
.\run.ps1 all             # runs Exp_01 … Exp_23 one after another
.\run.ps1 03 --vus 5 --duration 10s    # quick smoke test; extra args are passed to k6

```

If scripts are blocked: `Set-ExecutionPolicy -Scope Process Bypass`

**Without the runner** (ensure output directory `..\raw-data\results\b` exists first):

```powershell
k6 run `
    -e SYSTEM_TYPE=$env:SYSTEM_TYPE `
    -e BASE_URL=$env:BASE_URL `
    -e TEST_TOOL=$env:TEST_TOOL `
    --tag test_title="$TestName" `
    --out json="$($env:RESULTS_DIR)/${TestName}_metrics.json" `
    --summary-export="$($env:RESULTS_DIR)/${TestName}_summary.json" `
    "$($env:EXP).js"
```

```

> k6 does not read `.env` by itself – that is why `run.ps1` loads it first. If `SYSTEM_TYPE` is not set at all, it defaults to `a`.

## Results & Logfiles

Every run outputs data into the `..\raw-data` structure outside `testscripts`:

| Path | Purpose |
| --- | --- |
| `..\raw-data\results\<system>\` | Holds the aggregated k6 JSON and summary outputs (e.g., `..\raw-data\results\a\Exp_01_20261004_153000.json`). |
| `..\raw-data\logfiles\<system>\<exp>\` | Holds experiment CSVs and detailed log outputs created during instances (e.g., `..\raw-data\logfiles\a\exp1\Exp_01.csv`). |

The file names contain timestamp information so runs never overwrite each other.

Notes:

* Raw JSON gets big (tens of MB for 10-minute runs, hundreds of MB for Exp_21 / Exp_23). Set `JSON_GZIP=true` to save it as `.json.gz`.
* k6 exit code 99 means a **threshold failed**, not that the run broke. The data is still saved and valid (the stress tests are *expected* to cross thresholds).
* Quick latency check from the raw file (needs [jq](https://jqlang.github.io/jq/)):
`jq -c 'select(.type=="Point" and .metric=="http_req_duration") | .data.value' ..\raw-data\results\a\Exp_01_*.json`

## Procedure between experiments

Each experiment must start from the **same system state**, otherwise results are not comparable. For example, `POST /api/orders` keeps adding rows, so the heavy report/analytics endpoints (Exp_05, 06, 11, 12, 17, 18) get slower with every run if the DB is not reset. The Docker restart is done **manually** (not by the script).

Do this after each run and before the next:

1. **Confirm the run finished properly** – k6 printed its end-of-test summary, and output files exist in `..\raw-data\results\<system>\` and `..\raw-data\logfiles\<system>\<exp>\` and are not empty. Threshold failures are OK; a crash or `connection refused` is not.
2. **Save server-side data first** – if the backend/ML framework stores request logs or metrics (tagged by `x-experiment-id`) in a Docker volume, copy or export them into `..\raw-data\logfiles\<system>\<exp>\` **before** `down -v`.
3. **Stop all load** – no k6 process still running (`Get-Process k6`). Never run two experiments at once.
4. **Cool down** – about 2 min after normal runs, 5 min after burst/stress runs (Exp_13–18, 21, 22, 23).
5. **Restart the correct system** (in that system's compose folder):
```powershell
docker compose down -v      # -v deletes volumes so the DB is re-created and re-seeded
docker compose up -d

```


Do this for **system a or system b**, whichever you are about to test.
6. **Wait until the API is ready, then verify the seed** (expect 200, 404, 200, 404):
```powershell
curl.exe -s -o NUL -w "%{http_code}`n" http://localhost:3000/api/users/20
curl.exe -s -o NUL -w "%{http_code}`n" http://localhost:3000/api/users/21
curl.exe -s -o NUL -w "%{http_code}`n" http://localhost:3000/api/orders/200
curl.exe -s -o NUL -w "%{http_code}`n" http://localhost:3000/api/orders/201

```


If users 21 / orders 201 exist, the DB was not reset (plain `down` keeps volumes).
7. **Check `.env**` – `SYSTEM_TYPE` and `BASE_URL` match the system you just started (`a` or `b`).
8. **Keep the machine quiet** – k6 (up to 1200 VUs) and the containers share the same CPU on localhost.
9. **Run the next experiment**, then repeat from step 1.

> `.\run.ps1 all` runs the experiments back-to-back with only the `COOLDOWN_SECONDS` pause – it does **not** restart Docker or reset the DB. For clean data, run experiments one at a time with the procedure above.

## Experiments

| Exp | Pattern | Endpoint | Load |
| --- | --- | --- | --- |
| 01–06 | Steady, isolated | L1, L2, M1, M2, H1, H2 | 50 VUs, 10 min |
| 07–12 | Peak, isolated | L1, L2, M1, M2, H1, H2 | 50 → 300 VUs, 10 min |
| 13–18 | Burst, isolated | L1, L2, M1, M2, H1, H2 | 50 → 500 VUs, 5 min |
| 19 | Steady, combined | All (30/30/15/15/5/5 %) | 100 VUs, 10 min |
| 20 | Peak, combined | All | 100 → 500 VUs, 10 min |
| 21 | Burst, combined | All | 100 → 1000 VUs, 5 min |
| 22 | Mixed, combined | All | 50–700 VUs, 15 min |
| 23 | Mixed stress, combined | All | 100–1200 VUs, 15 min |

Endpoints: L1 `GET /api/users/:id`, L2 `GET /api/orders/:id`, M1 `POST /api/orders`, M2 `PATCH /api/orders/:id/status`, H1 `GET /api/reports/user-orders`, H2 `GET /api/analytics/order-summary`.

## Headers sent on every request

`x-system-type` (from `.env`), `x-traffic-pattern`, `x-workload-type`, `x-endpoint-group`, `x-test-tool`, `x-experiment-id` (`Exp-01` … `Exp-23`), `x-concurrent-users`.
