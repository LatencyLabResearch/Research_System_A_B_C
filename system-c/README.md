# System C starter — ML-informed routing and predictive scaling

Research: Decision-Aware Machine Learning Framework for Pre-Execution Latency Prediction in Web Applications.

## Status and scope

This is still an experimental integration, not a validated ML research result. Experiment 05 recorded 18.91% prediction coverage, with 76.10% circuit bypasses, while Experiment 18 ran with inference off. The implementation here makes configuration explicit, bounds sidecar execution, and prevents one isolated failure from opening the shared circuit. It does not claim runtime coverage or latency improvement. Defaults keep inference off and reference-backend mapping disabled. Real-model inference requires `C_INFERENCE_MODE=model` and `C_FEATURE_MAPPING_MODE=reference_backend_experimental`. Inference failures continue to fall back to round-robin; predictive routing and scaling remain separate switches and are off in the diagnostic profile.

The System C configuration and Lua files preserve the local active-pool, telemetry, prediction-window and UDS inference interfaces. The shared backend app change is gated by `RESEARCH_TRUST_GATEWAY_REQUEST_ID=1`, which Compose sets only for System C. System C uses a separately tagged app image so Systems A and B retain their baseline image.

## Install

Use the existing root `.env`; keep A/B files and images unchanged. System C builds its own app image and adds an inference sidecar allocation. Append only the desired C variables from `config.example.env` or override with PowerShell `$env:...`. Do not start A, B, and C together because gateway and PostgreSQL ports/names conflict. Coordinate any change to an already running research stack before starting C. Preserve database volumes and experiment logs; do not use `down -v`.

From PowerShell in `system-c`:

```powershell
New-Item -ItemType Directory -Force experiment_logs,decision_logs | Out-Null
$env:C_RUN_ID='C-dev-001'
$env:C_INFERENCE_MODE='off'
$env:C_ROUTING_ENABLED='0'
$env:C_SCALING_ENABLED='0'
docker compose --env-file ../.env config
docker compose --env-file ../.env build instance1 instance2 instance3 instance4 instance5 inference autoscaler
docker compose --env-file ../.env create instance3 instance4 instance5
docker compose --env-file ../.env up -d --wait postgres instance1 instance2 nginx inference autoscaler
docker compose --env-file ../.env exec nginx openresty -t
docker compose --env-file ../.env logs --tail 30 autoscaler
Invoke-RestMethod http://localhost:3000/lb-health
Invoke-RestMethod http://localhost:3000/api/users/1 -Headers @{'x-system-type'='system-c';'x-experiment-id'='Smoke-01'}
Get-Content decision_logs/requests.jsonl -Tail 5
```

The `/lb-health` endpoint checks the gateway process only. The API request verifies backend readiness (the controller must have published health state; retry only if still starting). If the OpenResty image uses `nginx -t` instead of `openresty -t`, use the matching binary. Never issue a plain `up` without service names: it would start the standby containers.

## Smoke-test sequence (no ML model)

1. Off: both flags 0; issue API requests; verify RR and 2 active instances.
2. Synthetic routing only: set mode `synthetic`, routing 1, scaling 0 and `C_SYNTHETIC_MS=450`; restart/recreate the C stack with the same explicit service selection (fresh run recommended). Verify `source=synthetic`, `policy=least_inflight`, no scaling. Do not label synthetic values as predictions from XGBoost.
3. Synthetic scaling only: routing 0, scaling 1; sustained k6 requests generate a rolling trend. Inspect controller logs and `docker compose ps`. Scale-up requires coverage, persistence and cooldown; the initial cooldown is 30s. A single request cannot trigger scale-up.
4. Both flags 1, synthetic 450: adaptive routing and scale-up can coexist. For neither, set both flags 0 (or synthetic latency in hysteresis band). Fixed synthetic values do not establish model accuracy or predictive usefulness.
5. Fail sidecar during requests: `docker compose --env-file ../.env stop inference`; keep sending requests. Verify healthy backend availability and `round_robin`. The shared circuit opens only after the configured consecutive service-failure threshold, then admits one recovery probe after cooldown. Do not do this during a final comparison unless intentionally testing failure recovery.
6. Run `py -3.13 -m unittest tests.test_inference_config tests.test_inference_concurrency tests.test_inference_benchmark tests.feature_mapping_test tests.model_reference_test -v`, `py -3.13 tests/inference_test.py` (UDS checks require uvicorn and h11), `node --test tests/policy.test.mjs`, and `texlua tests/routing_test.lua; texlua tests/circuit_test.lua` if LuaTeX is available. These are local tests, not full Docker integration.

## ML handoff

The delivery metadata identifies `CU__xgboost__T00__100000`: XGBoost, F3_v2, 100,000 training rows, target `response_time_ms`, and the 15 features below. The training configuration has no numeric future horizon; it predicts the arriving request's response duration. Preprocessing is a fitted scikit-learn pipeline: median numeric imputation, most-frequent categorical imputation, one-hot encoding (`handle_unknown=ignore`), then XGBRegressor. The serving adapter verifies and reuses this fitted pipeline; it never fits anything. It obtains categorical vocabularies from the loaded fitted encoder and rejects categories outside those vocabularies.

There is no ML-approved common aggregation for the nine backend features. The optional experiment pins one `C_REFERENCE_BACKEND_ID` (default `instance1`) and uses all nine values from that single fresh, healthy peer snapshot to build one common row. OpenResty then independently selects the execution peer. This keeps inference to once per eligible request but changes feature meaning: the training row used telemetry from the instance that served that request, while the experimental prediction uses the configured reference instance and the selected execution instance may differ. The model's per-request target and scale thresholds therefore do not become validated system-wide latency estimates. Compare reference IDs and routing outcomes in separate, clearly labeled runs before proposing a research method.

The finalization script marked CU `experimental_only` because it failed both subgroup comparison screens. It allowed at most +1% MAE and +3% RMSE and high-latency MAE versus the reference models. Against same-algorithm references, System A MAE worsened 1.123% and System B high-latency MAE worsened 3.164%. Against the best separate models, System B MAE worsened 3.019%. No combined candidate passed. This label was not set by a measured deployment budget: `MAX_P95_MS` is unset. Separately, the offline single-row pipeline benchmark for CU reports p95 6.850 ms and max 7.555 ms; that does not meet the project's 1 ms objective and is not an end-to-end UDS measurement. Runtime feature availability is separately marked false and deployment validation is false.

The bundle contract deliberately records a null numeric horizon plus an explanation from the training target metadata, and labels the output as an experimental reference-backend conditional estimate. The artifact itself is mounted read-only at `/bundle/model.joblib`; it is not copied or modified. Do not interpret contract scope as model approval.

Gateway `features.lua` still builds **observations**, not a final feature vector. Its collector includes request fields, pool membership, cached nested backend `/metrics` telemetry, and in-flight counts. The reference mapper selects exactly one configured healthy peer snapshot; it never averages or predicts per peer. `k6_vu_id` is deliberately not called concurrent_users because scripts send `__VU` (a VU ID). System C telemetry requests are included by the existing backend collector in active-connection, request-rate, and completed-latency windows, while `requestLogger` excludes `/health` and `/metrics` from CSV rows. This monitoring effect and the backend-local versus reference-local feature difference must be accounted for in comparison runs. Existing `system_type` labels may also be out of distribution in C. All inference remains in the pre-routing access phase, not the balancer phase.

## Policy defaults (provisional, calibrate on development/validation experiments)

| Parameter | Initial value |
|---|---|
| Routing switch | current prediction >= 300 ms |
| Scale-up | time-weighted mean >= 400 ms, nonnegative recent-half change, 10s persistence |
| Scale-down | time-weighted mean <= 150 ms, nonpositive recent-half change, 30s persistence |
| Window | 10 completed 1s buckets; >=60% coverage, >=20 samples, newest bucket <=2s old |
| Scale polling | 5s after previous cycle |
| Cooldown | 30s, including startup and after attempted actions |
| Range | 2–5; one standby per action |
| Health polling | 1s nominal, controller monitor independent of scaling actions |
| Health freshness | 5s |
| Startup health limit | 45s |
| Drain | 5s grace + up to 35s wait; do not stop if requests remain |
| Inference deadline | 50ms overall RPC deadline; no retries; configurable threshold/cooldown circuit breaker |
| Max outstanding inference calls | 32 |

Prediction trend is equal-weight mean of populated one-second bucket means; delta compares recent and earlier halves. Buckets are separated by source and current pool signature, retained 60s; only closed seconds are read. This avoids stale pre-expansion predictions driving immediate additional scaling. No scale-down from missing traffic/predictions. No fallback CPU trigger. Freshness/health guard can hold scaling. Health status is last observed, not an instantaneous guarantee. Shared in-flight counter uses actual proxy assignment/completion; if a worker crashes, counters can leak until restart and drain may conservatively abort. Controller startup reconciles running standby containers; if a scale operation fails, retry is guarded by cooldown and log. Monitor and scaling are separate loops; some transient pool/telemetry timing gaps are possible. A controller outage beyond TTL fails closed rather than routing to unknown unhealthy backends. Sidecar outage alone does not affect health monitoring. Test these explicitly.

## Experimental logging

`decision_logs/requests.jsonl` logs request ID, arrival/prediction timestamps, run/experiment ID, predicted latency, model ID/source, feature mapping mode, reference backend ID, routing policy, selected peer, pool size, reason, inference and timing fields, HTTP status, gateway actual upstream and total times. Times ending `_s` are seconds; `_ms` are milliseconds. Autoscaler logs include telemetry, scaling evaluations, start/stop, drains and failures. System C overwrites incoming IDs with Nginx request IDs and the C-only app environment records those IDs in the existing 29-column CSV; A/B continue generating UUIDs. The evaluator joins only by request ID and reports results by endpoint, experiment, routing policy, mapping mode and reference backend. k6 remains the source for client-observed latency and throughput.

```powershell
docker compose --env-file ../.env logs --no-color --no-log-prefix autoscaler | Set-Content -Encoding utf8 decision_logs/scaling.jsonl
python tools/analyze_decisions.py decision_logs/requests.jsonl --run-id C-dev-001
```

`feature_mapping_ms` measures the mapper, and `feature_validation_ms` measures the ordered mapped-row validation. `feature_build_ms` retains its prior meaning as their combined duration. `dataframe_build_ms` is the one-row DataFrame allocation. Live inference still calls the frozen `Pipeline.predict` method; temporary wrappers measure the fitted preprocessor's `transform` and estimator's `predict` calls, then restore those methods in `finally`. `pipeline_predict_ms` includes both component calls and pipeline dispatch overhead. `inference_ms` retains its legacy scope: DataFrame construction, `Pipeline.predict`, and output validation; `model_path_ms` is the same internal total. These are nested component timings, not additive to `inference_ms`.

`queue_wait_ms` is measured by the sidecar's monotonic clock. `server_ms` retains the prior pre-finalization server scope. `response_construction_ms` and `response_serialization_ms` are separately measured and returned in internal response headers, and `server_processing_ms` measures request handling through JSON serialization completion before ASGI socket delivery. Thus `server_ms`, response construction, and serialization are sequential server portions; queue and model stages are included within `server_ms`, not extra time to add to it. `rpc_ms` measures gateway serialization, UDS exchange, admission, server work, and response decode. `rpc_residual_ms = rpc_ms - server_ms` remains an estimate of work outside legacy `server_ms`, **not pure socket transit**. `pre_route_ms` covers observation, inference, policy, and backend reservation; it includes RPC and excludes later balancer/upstream work and logging. Gateway timing fields stay blank when a structured sidecar response was not received; unavailable measurements are not recorded as zero.

The configured RPC deadline remains 50ms. The sidecar reserves up to 5ms (10% for smaller budgets) inside the received relative budget for structured response finalization, so queued/active deadline responses have time to reach the gateway. The gateway still records and classifies socket status/header/body timeouts as real RPC failures if they occur. Lua uses Linux monotonic time when available; fallback to ngx millisecond time is flagged and excluded from sub-ms conclusions. The supplied results for the same 51-request burst are:

| Run | Workers | Queue / worker | CPUs | Coverage | RPC failures | Mean pre-route |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1 | 0 | 1 | 23.53% | 0 | 10.82ms |
| B | 1 | 2 | 1 | 43.14% | 6 | 22.89ms |
| C | 2 | 2 | 1 | 52.94% | 15 | 30.80ms |
| D | 2 | 2 | 2 | 58.82% | 12 | 32.15ms |

All HTTP requests succeeded, and Test D reported no additional CPU-quota throttling events. These results show that more capacity coincided with higher coverage, but also more RPC failures and higher mean pre-route time; they do not isolate mapping, preprocessing, XGBoost, queue, or transport cost. The saved estimator specifies `n_jobs=2` while Compose sets OMP/BLAS/MKL thread environment limits to one. That is a threading interaction to measure, not evidence that oversubscription caused the observed failures. The diagnostic benchmarks below are needed before attributing the bottleneck or claiming an optimization.

## k6 and research comparisons

Use the same 23 existing JS scripts and `SYSTEM_TYPE=system-c` with the original URL http://localhost:3000. For example from `load-tests`:

```powershell
New-Item -ItemType Directory -Force results | Out-Null
k6 run -e SYSTEM_TYPE=system-c -e BASE_URL=http://localhost:3000 -e TEST_TOOL=k6 --out json=results/C_Exp_01_metrics.json --summary-export=results/C_Exp_01_summary.json Exp_01.js
```

Recommended runs: A static; B reactive; C off (2 fixed, RR); C shadow (model predictions but both flags off); C routing only; C scaling only; C full. C off/shadow are ablations, not replacements for the two established baselines. Use clean database states, equivalent images, host limits, workload stages, repetitions, identical k6 client configuration, randomized run ordering where practical, documented sidecar overhead. Measure resource-seconds and active-instance time as well as response distributions; do not claim improvements from added capacity alone. Extra C health/metrics polls can change backend rolling metrics, so audit monitoring effects. C proxy config retains paths, headers, ports and timeouts from common config, but disables upstream retries and removes internal gateway error redirect to preserve reservation/log context. This is an intentional availability/measurement behavior difference; verify failure behavior and harmonize proxy error/retry settings in a separate, documented sensitivity test if needed. Original A/B code is not modified by this package.

## Validation performed here

- Python syntax compilation passed. Twelve Python unit tests passed across runtime configuration, bounded admission/cancellation, reference feature mapping, and prediction output validation.
- The model reference/parity test was skipped because NumPy is missing from the local Python 3.13 environment. Three UDS integration tests were skipped because Uvicorn and h11 are unavailable.
- All six Node autoscaler policy tests passed.
- `docker compose ... config --quiet` passed for the diagnostic override. Docker printed an access warning for the local `C:\Users\vipus\.docker\config.json`; it did not prevent the static Compose check. No image builds, container starts, or workload tests were run.
- Lua/OpenResty and shell interpreters were unavailable, so the circuit/routing Lua tests and `start.sh` shell syntax check could not run. The Compose check does not validate Nginx configuration inside the image.
- Real artifact deserialization, categorical-vocabulary extraction, split-stage parity, live UDS behavior, CPU throttling, circuit concurrency, inference coverage, latency, scaling, and load-test results remain unverified.
- `git diff --check` passed. Existing uncommitted changes in `load-tests/.env` and unrelated untracked root files were preserved.
- The measured ML delivery benchmark has single-row pipeline p95 6.850 ms, so this candidate has not met the below-1-ms research objective. Do not treat experimental shadow output as a completed System C result.

## Integration status and measurement notes

`/metrics` retains its existing `cpu`, `mem`, `eventLoopLagMs`, and `uptime` fields and adds `serving_features` from the existing request collector. Autoscaler probes carry that nested object unchanged into the existing internal telemetry publication; application requests still use only cached telemetry. `/health` and `/metrics` are not excluded by `metricsCollector`, so both contribute to active-connection/request-rate counters and the completed latency window. `requestLogger` excludes them from CSV output. Thus monitoring traffic affects the values reported in serving features, as it does in the existing runtime collector; this change does not alter the historical calculation to hide it. Compare this explicitly with ML training snapshots.

System C overwrites the client-provided `X-Research-Request-ID` with Nginx `$request_id`, returns that ID in the response header, and trusts the valid 32-hex header in the shared application only when `RESEARCH_TRUST_GATEWAY_REQUEST_ID=1`. System A/B keep generated UUIDs. This enables exact request-ID joins without changing the 29-column CSV schema.

Run prediction evaluation after a model-approved run has produced matching IDs:

```powershell
python tools/evaluate_predictions.py decision_logs/requests.jsonl experiment_logs/raw/request-instance-1.csv experiment_logs/raw/request-instance-2.csv --target-column response_time_ms
```

The evaluator excludes synthetic predictions, requires unique IDs on both sides, reports duplicates and unmatched records, and measures against backend middleware `response_time_ms`. It does not use gateway upstream duration or k6 client latency. The XGBoost delivery metadata identifies CU / unseen experiments / F3_v2 / 100,000 training rows and the 15-feature order in `ml/final_ml_delivery/runtime/feature_contract.json`; however, selection status is `experimental_only`, the combined screen failed, and runtime feature availability/deployment remain unverified. The reported test MAE/RMSE/R² do not validate System C serving. The checked-in contract and mapper are expressly for a reference-backend experiment; no approved system aggregation exists for CPU, connections, rate, or historical latency features. Do not describe this conditional estimate as system-wide latency or a final research method.

## PowerShell deployment and verification sequence

Commands below are run from the repository root unless noted. They do not start any workload or change the root `.env` automatically. Preserve existing `.env` values and append/adjust only the System C variables for each mode. Do not run A/B and C together because they share the gateway and PostgreSQL ports/names.

```powershell
Set-Location system-c
New-Item -ItemType Directory -Force experiment_logs, decision_logs | Out-Null
# Keep the safe defaults for baseline telemetry verification.
$env:C_INFERENCE_MODE = 'off'
$env:C_ROUTING_ENABLED = '0'
$env:C_SCALING_ENABLED = '0'
$env:C_APP_IMAGE = 'research-common-app:system-c-telemetry-v1'
# 1-5. Validate configuration and build only the System C app, inference, and controller images.
docker compose --env-file ../.env config --quiet
docker compose --env-file ../.env build instance1 instance2 instance3 instance4 instance5 inference autoscaler
# 6. Create standby containers without starting them.
docker compose --env-file ../.env create instance3 instance4 instance5
# 7. Start base pool and System C services. Existing running stacks must be stopped manually first.
docker compose --env-file ../.env up -d --wait postgres instance1 instance2 nginx inference autoscaler
# 8. Check exposed metrics and cached telemetry/controller events.
Invoke-RestMethod http://localhost:3000/metrics | ConvertTo-Json -Depth 6
docker compose --env-file ../.env logs --tail 50 autoscaler
# 9. With inference off, confirm the sidecar reports disabled; the frozen artifact is mounted read-only for optional experimental use.
docker compose --env-file ../.env logs inference
# 10. After pinned-runtime reference tests pass and the research team approves the experimental mapping, enable shadow mode.
$env:C_INFERENCE_MODE = 'model'; $env:C_ROUTING_ENABLED = '0'; $env:C_SCALING_ENABLED = '0'
docker compose --env-file ../.env up -d --force-recreate nginx inference autoscaler
# 11. Send an eligible API request and inspect real-model records only after MODEL_READY appears.
Invoke-RestMethod http://localhost:3000/api/users/1 -Headers @{'x-experiment-id'='C-shadow-check'}
Get-Content decision_logs/requests.jsonl -Tail 10
# 12. Compare response ID with gateway log and backend CSV using the same 32-hex ID.
$response = Invoke-WebRequest http://localhost:3000/api/users/1 -Headers @{'x-experiment-id'='C-id-check'}
$response.Headers['X-Research-Request-ID']
Select-String -Path decision_logs/requests.jsonl, experiment_logs/raw/request-instance-*.csv -Pattern $response.Headers['X-Research-Request-ID']
# 13. Existing overhead analysis (after requests):
python tools/analyze_decisions.py decision_logs/requests.jsonl --run-id dev-001
# Predicted-versus-actual (after real model traffic and CSV rows exist):
python tools/evaluate_predictions.py decision_logs/requests.jsonl experiment_logs/raw/request-instance-1.csv experiment_logs/raw/request-instance-2.csv
# 14. Adaptive routing only; requires approved model and real predictions.
$env:C_INFERENCE_MODE = 'model'; $env:C_ROUTING_ENABLED = '1'; $env:C_SCALING_ENABLED = '0'
docker compose --env-file ../.env up -d --force-recreate nginx inference autoscaler
# 15. Predictive scaling only; requires approved model and fresh prediction volume.
$env:C_INFERENCE_MODE = 'model'; $env:C_ROUTING_ENABLED = '0'; $env:C_SCALING_ENABLED = '1'
docker compose --env-file ../.env up -d --force-recreate nginx inference autoscaler
# 16. Complete System C; requires the same approved model and validated contract.
$env:C_INFERENCE_MODE = 'model'; $env:C_ROUTING_ENABLED = '1'; $env:C_SCALING_ENABLED = '1'
docker compose --env-file ../.env up -d --force-recreate nginx inference autoscaler
```

For experimental shadow mode, add these settings before recreating the services in step 10; keep both intervention switches off:

```powershell
$env:C_INFERENCE_MODE = 'model'
$env:C_FEATURE_MAPPING_MODE = 'reference_backend_experimental'
$env:C_REFERENCE_BACKEND_ID = 'instance1'
$env:C_ROUTING_ENABLED = '0'
$env:C_SCALING_ENABLED = '0'
```

The inference log must show `MODEL_READY`; request decisions must include `feature_mapping_mode=reference_backend_experimental` and `reference_backend_id=instance1`. A missing, unhealthy, stale, or unknown reference input returns an inference failure and preserves round-robin fallback. The four intervention combinations remain `0/0`, `1/0`, `0/1`, and `1/1` for routing/scaling. Do not enable scaling or adaptive routing until the reference-mapping experiment and model parity checks have been reviewed by the research team. Synthetic mode remains a plumbing test only. Neither the offline benchmark nor this experimental mapping establishes the below-1-ms requirement; measure live UDS and full pre-route timing, including failures and timeouts.

## Runtime verification commands

Run these manually only when System C may use the gateway and database. They are instructions; no containers are started by the integration work.

```powershell
# Image and Compose checks after building the images in the sequence above.
docker compose --env-file ../.env config --quiet
docker compose --env-file ../.env images
docker image inspect $env:C_APP_IMAGE --format '{{.Id}}'

# Backend telemetry and round-robin while inference stays off.
Invoke-RestMethod http://localhost:3000/metrics | ConvertTo-Json -Depth 6
1..8 | ForEach-Object { Invoke-RestMethod http://localhost:3000/api/users/1 | Out-Null }
Get-Content decision_logs/requests.jsonl -Tail 8

# UDS health exchange inside the sidecar; inference is not exposed over TCP.
docker compose --env-file ../.env exec inference python -c "import socket; s=socket.socket(socket.AF_UNIX); s.settimeout(2); s.connect('/run/ml/predict.sock'); s.sendall(b'GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n'); print(s.recv(4096).decode()); s.close()"

# Exact request ID in the gateway response, JSONL decision log, and backend CSV.
$response = Invoke-WebRequest http://localhost:3000/api/users/1 -Headers @{'x-experiment-id'='C-id-check'}
$requestId = $response.Headers['X-Research-Request-ID']
Select-String -Path decision_logs/requests.jsonl, experiment_logs/raw/request-instance-*.csv -Pattern $requestId

# Artifact load, fitted category extraction, single-row prediction and pipeline parity.
# Run from an activated Python 3.13.3 environment with the exact pinned ML packages.
py -3.13 -m unittest system-c.tests.model_reference_test -v

# After the model reference test passes, explicitly opt into shadow inference only.
$env:C_INFERENCE_MODE = 'model'
$env:C_FEATURE_MAPPING_MODE = 'reference_backend_experimental'
$env:C_REFERENCE_BACKEND_ID = 'instance1'
$env:C_ROUTING_ENABLED = '0'
$env:C_SCALING_ENABLED = '0'
docker compose --env-file ../.env up -d --force-recreate inference nginx autoscaler
docker compose --env-file ../.env logs --tail 50 inference | Select-String 'MODEL_READY|CATEGORICAL_VOCABULARY|MODEL_UNAVAILABLE|MODEL_DISABLED'
Invoke-RestMethod http://localhost:3000/api/users/1 -Headers @{'x-experiment-id'='C-reference-shadow'}
Select-String -Path decision_logs/requests.jsonl -Pattern 'reference_backend_experimental'

# Overhead and matched prediction-versus-backend-response evaluation.
python tools/analyze_decisions.py decision_logs/requests.jsonl --run-id C-dev-001
python tools/evaluate_predictions.py decision_logs/requests.jsonl experiment_logs/raw/request-instance-1.csv experiment_logs/raw/request-instance-2.csv --target-column response_time_ms
```

The parity test checks the adapter against the same fitted pipeline's `predict` result with the ML evaluation's nonnegative postprocessing. It does not validate the reference-backend experiment as a system-level estimate. Keep scaling and adaptive routing off until the research team reviews reference-ID, accuracy, and overhead results.

## Inference reliability diagnostic

The selected candidate remains `experimental_only`. Its target remains the arriving request's `response_time_ms`, and its existing 15 features and fitted preprocessing are unchanged. `reference_backend_experimental` maps one configured healthy backend snapshot before routing; it may not describe the backend ultimately selected and is not approved for predictive decisions.

Inference modes and interventions are independent:

| Setting | Meaning |
| --- | --- |
| `C_INFERENCE_MODE=off` | No prediction attempt; normal round-robin. |
| `C_INFERENCE_MODE=model` | Experimental fitted XGBoost pipeline, requiring the reference mapping mode. |
| `C_INFERENCE_MODE=synthetic` | Synthetic plumbing value only; never an ML result. |
| Shadow mode | Model enabled with routing and scaling both `0`; valid prediction is logged and routing remains round-robin. |
| Predictive routing | `C_ROUTING_ENABLED=1`; not enabled by the diagnostic profile. |
| Predictive scaling | `C_SCALING_ENABLED=1`; not enabled by the diagnostic profile. |

The incoming `x-system-type` label is recorded only as request metadata by the feature context. It does not select the inference mode. The active system configuration is set by Compose environment values.

The circuit is shared across OpenResty workers and uses a shared-dictionary lock to serialize state changes. In CLOSED, consecutive service failures open the circuit at the configured threshold; one failure does not. OPEN bypasses RPC until cooldown. HALF_OPEN admits only the configured bounded probe count (diagnostic default one); success closes it and a service failure reopens it. Expected 429 capacity rejections do not increment the service-failure count or open the circuit. An overloaded half-open probe releases its probe permit and leaves the circuit HALF_OPEN; a later probe must succeed before recovery is declared. Gateway logs distinguish capacity rejection, queued expiry, actual service failure, circuit state, and the service-failure count. Connection failures, transport timeouts, unavailable models, invalid service responses, and relevant server failures remain circuit-protected. Request feature errors, local admission rejection, unsupported endpoints, and stale/missing telemetry do not count as service failures. Bypass always continues with safe round-robin among healthy active backends.

Inference uses one active synchronous prediction per worker. `C_INFERENCE_QUEUE_CAPACITY` accepts only `0` or `2` and defaults to `0`; queued work is FIFO, expires against a relative gateway budget translated into the sidecar's own monotonic clock, and never causes an active thread permit to be released early. The bounded queue can reduce immediate rejections for short bursts, but does not guarantee completion when work cannot finish before the RPC deadline. `/health` remains independent of inference queue wait.

For a controlled shadow-mode comparison, both profiles keep the same model, one worker, one execution slot, 50ms RPC deadline, predictive routing off, and scaling off. Build the changed inference image once, then run each profile separately and save its distinct run ID. These commands are provided for the operator to run; this change did not start, stop, or recreate containers:

```powershell
Set-Location system-c
docker compose --env-file ../.env --env-file config.breaker-only.env build inference
docker compose --env-file ../.env --env-file config.breaker-only.env up -d --no-deps inference nginx
docker compose --env-file ../.env --env-file config.breaker-only.env exec -T nginx openresty -t
# Run and save the same concurrent workload as the baseline; inspect C-breaker-only rows.

docker compose --env-file ../.env --env-file config.breaker-queue2.env up -d --no-deps inference nginx
docker compose --env-file ../.env --env-file config.breaker-queue2.env exec -T nginx openresty -t
# Repeat the identical workload; inspect C-breaker-queue2 rows.
```

Use the same request set, concurrency levels, warm-up, and analysis command for both profiles. Compare prediction coverage, capacity rejections, queued expiries, service failures, circuit transitions, queue wait, RPC duration, and all-request pre-route overhead. The queued profile has not been shown to improve runtime performance; measure it in Docker before drawing that conclusion. The two Compose `up` commands recreate only the explicitly named inference and nginx services when run, and do not target the database or application services.

Each inference worker has one synchronous execution slot and a FIFO waiting queue bounded by `C_INFERENCE_QUEUE_CAPACITY`; overload receives an explicit 429 when both the slot and configured queue are occupied. Active permits remain held until synchronous model work finishes, including after client cancellation or an active deadline response. Limits are per process: total active sidecar slots equal `C_INFERENCE_WORKERS × C_INFERENCE_MAX_CONCURRENCY`, and waiting slots equal `C_INFERENCE_WORKERS × C_INFERENCE_QUEUE_CAPACITY`. `C_INFERENCE_MAX_CONCURRENCY` is currently validated as one because concurrent use of this fitted pipeline has not been established safe. One or two Uvicorn workers can be selected for later experiments, with one model copy per process and corresponding memory use; the two-worker UDS configuration has not been runtime-verified and is not the diagnostic recommendation. The frozen estimator records `n_jobs=2`; Compose also sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` to one. Confirm effective XGBoost threading and CPU throttling under the container CPU quota before benchmarking additional workers. The 50ms gateway RPC deadline is an overall budget recalculated for socket operations; it includes admission and server work from the gateway perspective and is not a per-stage timeout.

### Reproducible inference diagnostics

`inference/benchmark.py` has three separate modes. `model` compares the unchanged fitted pipeline call with the split-stage candidate on the same mapped 15-feature rows; it checks every generated prediction against `max(1e-9, abs(reference) × 1e-7)` before reporting results. Its fixtures cover all six supported endpoint/method pairs, absent/zero/one/large payload lengths, and valid low/upper telemetry edges. `uds` measures the private sidecar HTTP/Unix-socket path, and `http` measures a safe GET through the gateway while optionally summarizing matching decision-log stage fields. Every mode reports latency distribution and throughput; model mode also reports per-stage distributions and the observed estimator/native thread settings. Model mode tests in-memory `n_jobs` and `threadpoolctl` overrides; it never writes the fitted artifact. The live default remains `Pipeline.predict`; the split route is only a benchmark candidate.

After the image is built and runtime actions are authorized, run model-only thread comparisons inside the inference container:

```powershell
docker compose --env-file ../.env --env-file config.diagnostic.env exec -T inference python /app/benchmark.py --mode model --threads 2 --native-threads 1 --warmup 200 --repetitions 2000
docker compose --env-file ../.env --env-file config.diagnostic.env exec -T inference python /app/benchmark.py --mode model --threads 1 --native-threads 1 --warmup 200 --repetitions 2000
docker compose --env-file ../.env --env-file config.diagnostic.env exec -T inference python /app/benchmark.py --mode model --threads 2 --native-threads 2 --warmup 200 --repetitions 2000
```

Then compare service layers independently. UDS mode bypasses OpenResty and uses the mounted inference socket. HTTP mode below uses only `GET /api/users/1`; avoid a mutating endpoint for this diagnostic. Run the same request count/concurrency per comparison and keep run IDs separate:

```powershell
docker compose --env-file ../.env --env-file config.diagnostic.env exec -T inference python /app/benchmark.py --mode uds --requests 51 --concurrency 10
py -3.13 system-c/inference/benchmark.py --mode http --url http://localhost:3000/api/users/1 --requests 51 --concurrency 10 --experiment-id C-pipeline-http --decision-log system-c/decision_logs/requests.jsonl
```

Key configuration defaults and supported values:

| Variable | Default | Supported values / purpose |
| --- | --- | --- |
| `C_RUN_ID` | `dev` | Free-form run label. Diagnostic file sets `C-inference-diagnostic-001`. |
| `C_INFERENCE_MODE` | `off` | `off`, `model`, `synthetic`. |
| `C_FEATURE_MAPPING_MODE` | `disabled` | `disabled`, `reference_backend_experimental` for model, or `synthetic` for synthetic mode. |
| `C_REFERENCE_BACKEND_ID` | `instance1` | `instance1` through `instance5`; reference snapshot for experimental mapping. |
| `C_ROUTING_ENABLED` / `C_SCALING_ENABLED` | `0` / `0` | `0` or `1`; diagnostic values remain `0`. |
| `C_RPC_TIMEOUT_MS` | `50` | Integer 1–10000; one overall gateway RPC deadline. |
| `C_MAX_PENDING` | `32` | Integer 1–100000; shared gateway in-flight inference admission cap. |
| `C_CIRCUIT_FAILURE_THRESHOLD` | `5` | Integer 1–1000 consecutive service failures. |
| `C_CIRCUIT_OPEN_MS` | `250` | Integer 1–60000 monotonic cooldown. |
| `C_CIRCUIT_HALF_OPEN_MAX_PROBES` | `1` | Integer 1–16 recovery probes. |
| `C_INFERENCE_WORKERS` | `1` | `1` or `2` Uvicorn processes; each loads its own model copy. |
| `C_INFERENCE_MAX_CONCURRENCY` | `1` | Currently only `1` is accepted; active model work per worker. |
| `C_INFERENCE_QUEUE_CAPACITY` | `0` | `0` or `2` waiting requests per worker; bounded, deadline-aware FIFO. |
| `C_INFERENCE_CPUS` | `0.5` Compose fallback | Resource limit; diagnostic uses `1.0`, benchmark `0.5`, `1.0`, or `2.0` only when host capacity permits. |
| `C_INFERENCE_MEM` | `512m` | Docker memory limit. |
| `C_SYNTHETIC_MS` | `450` | Finite non-negative latency used only in synthetic mode. |

The diagnostic profile file is an override only; load it after the existing root `.env` so unrelated root settings remain intact. `config.example.env` keeps the ordinary inference-off configuration.

The Compose defaults are safe/off. For the explicit diagnostic profile, run these commands from the repository root in Windows PowerShell. Steps 1–4 only validate, inspect, build, and create standby containers; step 5 is the first command that starts services. Do not run the startup steps while another stack owns the shared ports/database. No Docker services or workloads were started during implementation.

```powershell
Set-Location system-c
# 1. Validate the effective Compose configuration without printing secrets.
docker compose --env-file ../.env --env-file config.diagnostic.env config --quiet
# 2. Confirm the frozen artifact checksum and the declared 15-feature contract.
py -3.13 -c "import hashlib,json,pathlib; c=json.loads(pathlib.Path('inference/bundle/contract.json').read_text()); p=pathlib.Path('../ml/final_ml_delivery/models/combined_ab/unseen_experiments/model.joblib'); print('model_id=',c['model_id'],'features=',len(c['feature_names']),'checksum_ok=',hashlib.sha256(p.read_bytes()).hexdigest()==c['artifact_sha256'])"
# 3. Build the System C services only.
docker compose --env-file ../.env --env-file config.diagnostic.env build instance1 instance2 instance3 instance4 instance5 inference autoscaler
# 4. Create standby backends without starting them.
docker compose --env-file ../.env --env-file config.diagnostic.env create instance3 instance4 instance5
# 5. Start System C in ML shadow mode; routing and scaling stay disabled.
docker compose --env-file ../.env --env-file config.diagnostic.env up -d --wait postgres instance1 instance2 nginx inference autoscaler
# 6. Check service state and Nginx configuration.
docker compose --env-file ../.env --env-file config.diagnostic.env ps
docker compose --env-file ../.env --env-file config.diagnostic.env exec nginx openresty -t
# 7. Check model readiness in sidecar logs; expect MODEL_READY for the selected ID.
docker compose --env-file ../.env --env-file config.diagnostic.env logs --tail 50 inference
# 8. Check the private Unix socket health endpoint from inside the inference container.
docker compose --env-file ../.env --env-file config.diagnostic.env exec inference python -c "import socket; s=socket.socket(socket.AF_UNIX); s.settimeout(2); s.connect('/run/ml/predict.sock'); s.sendall(b'GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n'); print(s.recv(4096).decode()); s.close()"
# 9. Send one eligible request; x-system-type does not control inference.
Invoke-WebRequest http://localhost:3000/api/users/1 -Headers @{'x-system-type'='system-b';'x-experiment-id'='C-inference-diagnostic-001'}
# 10. Send 20 sequential requests.
1..20 | ForEach-Object { Invoke-RestMethod http://localhost:3000/api/users/1 -Headers @{'x-experiment-id'='C-sequential-20'} | Out-Null }
# 11. Controlled concurrency (PowerShell 7), four requests at a time.
1..20 | ForEach-Object -Parallel { Invoke-RestMethod http://localhost:3000/api/users/1 -Headers @{'x-experiment-id'='C-concurrent-4'} | Out-Null } -ThrottleLimit 4
# 12. Prediction coverage among eligible requests: successful / attempted.
$rows = Get-Content decision_logs/requests.jsonl | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.experiment_id -eq 'C-sequential-20' }
$attempted = @($rows | Where-Object { $_.prediction_attempted -eq '1' }).Count
$success = @($rows | Where-Object { $_.prediction_success -eq '1' }).Count
"attempted=$attempted successful=$success coverage=$([math]::Round(100*$success/[math]::Max(1,$attempted),2))%"
# 13. Inspect all-request timing and Linux container CPU throttling counters.
$rows | Select-Object prediction_ms,rpc_ms,pre_route_ms,reason,circuit_state
docker compose --env-file ../.env --env-file config.diagnostic.env stats --no-stream inference
docker compose --env-file ../.env --env-file config.diagnostic.env exec inference python -c "print(open('/sys/fs/cgroup/cpu.stat').read())"
# 14. Increase offered load gradually, checking overload and circuit state between stages.
# 15. Rerun load-tests/Exp_05.js only after sequential/concurrent checks and logs are sound.
```

The JSONL retains prior columns and adds prediction attempted/success fields, measured model and server timing, queue metrics, circuit state/failure count, pending count, inference worker PID, prediction start/completion, and routing timestamp. Live model logs now include mapping, validation, DataFrame, fitted preprocessing, estimator, output validation, response construction/serialization, server processing, RPC, and pre-route durations. `routing_disabled` is represented as a successful `shadow_prediction` reason with `prediction_success=1`. Compare prediction latency across all requests and report both `rpc_ms` and `pre_route_ms`; do not report only estimator time as full overhead. Live inference remains the fitted `Pipeline.predict` path by default. The split-stage helper is used only for parity and benchmark candidate measurements.

## Opt-in single-row preprocessing diagnostic

`C_INFERENCE_IMPLEMENTATION` accepts `pipeline` (default) or `single_row` (model mode only). The candidate reads fitted imputer statistics, transformer branch/column order, encoder vocabularies and unknown-category mode, dtype, output feature names, and sparse/dense setting from the deserialized artifact. It refuses unsupported fitted layouts. Missing-value handling follows the fitted input branch: numerical DataFrame columns coerce Python `None` to the configured NaN sentinel and use the fitted imputer statistic; for categorical object columns, actual NaN is imputed while Python `None` remains distinct and is passed to `OneHotEncoder(handle_unknown="ignore")` as an unknown category. Before selecting the candidate, service startup compares its transformed matrix representation and model predictions against `Pipeline.predict` on 277 deterministic rows, including all endpoint/method pairs, numeric boundaries, permitted null inputs, and unknown categorical strings. Selection uses the existing `max(1e-9, abs(reference) * 1e-7)` prediction tolerance and requires exact transformed matrix equality; any failure retains the fitted pipeline and logs the fallback reason. The `MODEL_READY`/`INFERENCE_IMPLEMENTATION` startup records include the derived audit. The model artifact and contract are not changed.

For model-only comparison, run `python /app/benchmark.py --mode model --bundle /bundle --warmup 200 --repetitions 2000`. By default it preserves the loaded estimator and native thread settings. Optional `--threads` and `--native-threads` flags remain available for separate controlled thread experiments; do not use them in the preprocessing comparison. It compares ordinary `Pipeline.predict`, instrumented pipeline stages, split-stage prediction, and the single-row candidate only when its parity gate passes. It uses the same input set and warm-up for all paths, interleaves execution order over two passes, and reports latency distributions, throughput, stage timings, parity, and derived preprocessor audit. `total_call_ms` includes instrumentation overhead for profiled paths; compare the ordinary pipeline result with the profiled pipeline result to gauge that overhead. This is a model-only diagnostic, not a Unix socket or full HTTP performance claim.

The controlled HTTP profiles `config.preprocessing-pipeline.env` and `config.preprocessing-single-row.env` have identical worker, queue, CPU, memory, RPC deadline, and shadow-mode settings. Run each as a separate experiment and compare successful prediction coverage and all-request timings; the candidate remains experimental until pinned-runtime parity and controlled runtime measurements are available. Successful candidate decision records set `inference_implementation=single_row`, omit unavailable pipeline-only timing fields such as `dataframe_build_ms` and `pipeline_predict_ms`, and set `dataframe_construction_avoided=1`. Internal adapter failures return a generic 500 to clients and emit a bounded structured `INFERENCE_ERROR` server log with request ID, worker, implementation, stage, exception type, and sanitized message; input validation failures remain 422.

Queue timing analysis accepts the current `inference_queue_wait_ms` JSONL key and the historical `queue_wait_ms` key. Blank or missing timing values remain absent. `tools/analyze_decisions.py` reports current and historical valid values in the same `queue_wait_ms` summary.

Model benchmark output uses strict JSON. Imputer missing sentinels such as NaN are rendered as the descriptive string `NaN` in the fitted audit. Empty timing samples retain a zero count with unavailable statistics omitted/null. Non-finite timing samples, predictions, parity differences, or unexpected nested result values are reported as diagnostic failures; unexpected result values are replaced with JSON null and include their exact field path. Transformed matrix parity checks compare sparse/dense representation, NaN masks, finite values, dtype, shape, and sparse format independently. On parity failure, the model diagnostic reports mismatch row/column counts, transformed indices and names, fitted/candidate values, fixture identifiers, likely operation categories, and up to 12 fixture examples. Interleaved model-path results report a common wall duration and each path's measured call-time distribution; they omit per-path throughput because paths share that interval.

After Docker runtime work is authorized, these PowerShell commands compare the same 51-request/concurrency-10 workload in separate runs. They rebuild and recreate only System C's inference and Nginx services. They have not been run as part of this code change.

```powershell
Set-Location system-c
docker compose --env-file ../.env --env-file config.preprocessing-pipeline.env config --quiet
docker compose --env-file ../.env --env-file config.preprocessing-pipeline.env build inference nginx
docker compose --env-file ../.env --env-file config.preprocessing-pipeline.env up -d --force-recreate inference nginx
docker compose --env-file ../.env --env-file config.preprocessing-pipeline.env logs --tail 100 inference
python inference/benchmark.py --mode http --url http://localhost:3000/api/users/1 --requests 51 --concurrency 10 --experiment-id C-preprocess-pipeline-001 --decision-log decision_logs/requests.jsonl
python tools/analyze_decisions.py decision_logs/requests.jsonl --experiment-id C-preprocess-pipeline-001

docker compose --env-file ../.env --env-file config.preprocessing-single-row.env config --quiet
docker compose --env-file ../.env --env-file config.preprocessing-single-row.env build inference nginx
docker compose --env-file ../.env --env-file config.preprocessing-single-row.env up -d --force-recreate inference nginx
docker compose --env-file ../.env --env-file config.preprocessing-single-row.env logs --tail 100 inference
docker compose --env-file ../.env --env-file config.preprocessing-single-row.env exec inference python /app/benchmark.py --mode model --bundle /bundle --warmup 200 --repetitions 2000
python inference/benchmark.py --mode http --url http://localhost:3000/api/users/1 --requests 51 --concurrency 10 --experiment-id C-preprocess-single-row-001 --decision-log decision_logs/requests.jsonl
python tools/analyze_decisions.py decision_logs/requests.jsonl --experiment-id C-preprocess-single-row-001
```

The feature map remains experimental and reference-backend conditional. The 15 feature order, units, categorical vocabulary and fitted imputers/encoder come from the existing delivery contract and fitted artifact; no learned transform is recreated by hand. Missing/stale reference telemetry is an explicit inference rejection. No request's actual response time is used to predict itself. Compose diagnostic overrides are in `config.diagnostic.env`; root `.env` values are not replaced. `config.example.env` preserves safe off defaults. The 50ms deadline is selected as a starting diagnostic budget based on the earlier reported 16.35ms mean and ~42.11ms p95 RPC values, not as a validated optimum.
