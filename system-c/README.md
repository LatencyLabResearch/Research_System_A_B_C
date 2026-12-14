# System C starter — ML-informed routing and predictive scaling

Research: Decision-Aware Machine Learning Framework for Pre-Execution Latency Prediction in Web Applications.

## Status and scope

This is an integration starter, not a completed ML research result. The real model is intentionally absent. No model is trained, altered or invented. `off` mode routes safely, `synthetic` mode emits a clearly labeled fixed test value, and `model` mode requires the ML team's exact artifact, contract and adapter. When missing, the sidecar returns 503 and the gateway continues round-robin over healthy active peers. Scaling holds when fresh predictions are insufficient. No CPU-based scaling fallback is silently substituted.

Source: supplied combined.txt, System B compose, common-http.conf, autoscaler, app routes and metrics. Original Lua source, .env, model, deployed images and Docker runtime were not supplied. The Lua files here are System C-compatible replacements, not edits of the unavailable original Lua. Compare and merge with your actual Lua files before deployment if your repo has additional behavior. The same shared-memory key `active_pool` and POST `/internal/pool` body `{ "pool": [{"id":"instance1","host":"instance1","port":3001}, ...] }` are preserved. Additional internal telemetry, prediction and in-flight endpoints are System C-only.

## Install

Copy the `system-c/` directory into the existing `ml-framework-V3/` root next to `system-b/`, `common/`, and `load-tests/`. Do not replace A/B files. Use the original root `.env`. Copy the desired C values from `config.example.env` to the root `.env` or override using PowerShell `$env:...`. Existing app/database/load balancer images and resource settings are retained. System C adds a sidecar allocation; disclose this resource cost. Do not start A, B, and C concurrently: port 3000 and postgres container name conflict. Stop the relevant running A or B stack first (without `-v` unless you intentionally want to destroy its experiment database).

From PowerShell in `system-c`:

```powershell
New-Item -ItemType Directory -Force experiment_logs,decision_logs | Out-Null
$env:C_RUN_ID='C-dev-001'
$env:C_INFERENCE_MODE='off'
$env:C_ROUTING_ENABLED='0'
$env:C_SCALING_ENABLED='0'
docker compose --env-file ../.env config
docker compose --env-file ../.env build inference autoscaler
docker compose --env-file ../.env create instance3 instance4 instance5
docker compose --env-file ../.env up -d --wait postgres instance1 instance2 nginx inference autoscaler
docker compose --env-file ../.env exec nginx openresty -t
docker compose --env-file ../.env logs --tail 30 autoscaler
Invoke-RestMethod http://localhost:3000/lb-health
Invoke-RestMethod http://localhost:3000/api/users/1 -Headers @{'x-system-type'='system-c';'x-experiment-id'='Smoke-01'}
Get-Content decision_logs/requests.jsonl -Tail 5
```

The `/lb-health` endpoint checks the gateway process only. The API request verifies backend readiness (the controller must have published health state; retry only if still starting). If the OpenResty image uses `nginx -t` instead of `openresty -t`, use the matching binary. The original images and root .env are required. Use `down -v` only before a deliberately fresh experiment, after preserving logs. It removes the database and shared socket volume; bind-mounted logs remain, so archive/clear those explicitly. Never issue a plain `up` without service names: it would start the standby containers.

## Smoke-test sequence (no ML model)

1. Off: both flags 0; issue API requests; verify RR and 2 active instances.
2. Synthetic routing only: set mode `synthetic`, routing 1, scaling 0 and `C_SYNTHETIC_MS=450`; restart/recreate the C stack with the same explicit service selection (fresh run recommended). Verify `source=synthetic`, `policy=least_inflight`, no scaling. Do not label synthetic values as predictions from XGBoost.
3. Synthetic scaling only: routing 0, scaling 1; sustained k6 requests generate a rolling trend. Inspect controller logs and `docker compose ps`. Scale-up requires coverage, persistence and cooldown; the initial cooldown is 30s. A single request cannot trigger scale-up.
4. Both flags 1, synthetic 450: adaptive routing and scale-up can coexist. For neither, set both flags 0 (or synthetic latency in hysteresis band). Fixed synthetic values do not establish model accuracy or predictive usefulness.
5. Fail sidecar during requests: `docker compose --env-file ../.env stop inference`; keep sending requests. Verify healthy backend availability, `round_robin` and failure/circuit-open reason; scaling holds once old valid predictions age out. Start inference again; the circuit expires after 1s. Do not do this during a final comparison unless intentionally testing failure recovery.
6. Run `node --test tests/policy.test.mjs`, `python tests/inference_test.py` (requires uvicorn and h11), and `texlua tests/routing_test.lua` if LuaTeX is available. The included `tests/` are local policy/UDS/mocked Lua tests, not full Docker integration.

## ML handoff

Ask the ML team for: finalized artifact and preprocessing, Python/library versions, exact feature names/order/types/units, categorical handling including system-c/unseen categories, feature source and timestamp semantics, target definition and horizon, valid input/golden examples and expected outputs, SHA-256, and an approved adapter. Use trusted artifacts only (pickle/joblib can execute code). Model must produce one system-level scalar; do not substitute per-instance prediction. If target is a future window average, use the correct horizon and evaluate against that future window, not current request time. If system-level feature meaning differs from backend-local training data, do not silently aggregate or rename. Stop integration until the model team confirms its valid serving contract.

Copy `inference/bundle/contract.example.json` to `contract.json`, fill it with approved values, copy the actual artifact to the bundle, and implement `adapter.py` based on `adapter.example.py` with `load_model`, `build_features` and `predict_ms`. The adapter is the ML team's serving code and must use the existing preprocessing, not fit it again. Populate `inference/requirements-model.txt` with exact dependency pins and align Python base image. Rebuild sidecar; model mode checks contract and artifact hash, and requires exact feature keys. It does not certify training-serving parity; validate golden examples and unknown category/missing feature behavior. Keep bundle fixed throughout each experimental run.

Gateway `features.lua` builds **observations**, not a final feature vector. It contains source-derived endpoint classifications, header labels, raw content length, pool membership, recent `/metrics` readings (CPU, mem, lag, uptime) and gateway in-flight counts. The adapter decides whether these match training features. `k6_vu_id` is deliberately not called concurrent_users because existing scripts send `__VU` (a VU ID). Backend rolling latency, request-rate/error windows, and true concurrency are not currently exposed by `/metrics`; add only the exact required telemetry after feature contract review. Gateway in-flight differs from backend active_connections (which includes the current request and monitoring requests); no fake substitution. Existing `system_type` labels may cause out-of-distribution behavior in C; do not disguise C as A/B without documented model team approval. All actual inference occurs before selection in access phase, not in balancer phase.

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
| Inference deadline | 5ms approximate operation deadline; no retries; one-second circuit after failure |
| Max outstanding inference calls | 32 |

Prediction trend is equal-weight mean of populated one-second bucket means; delta compares recent and earlier halves. Buckets are separated by source and current pool signature, retained 60s; only closed seconds are read. This avoids stale pre-expansion predictions driving immediate additional scaling. No scale-down from missing traffic/predictions. No fallback CPU trigger. Freshness/health guard can hold scaling. Health status is last observed, not an instantaneous guarantee. Shared in-flight counter uses actual proxy assignment/completion; if a worker crashes, counters can leak until restart and drain may conservatively abort. Controller startup reconciles running standby containers; if a scale operation fails, retry is guarded by cooldown and log. Monitor and scaling are separate loops; some transient pool/telemetry timing gaps are possible. A controller outage beyond TTL fails closed rather than routing to unknown unhealthy backends. Sidecar outage alone does not affect health monitoring. Test these explicitly.

## Experimental logging

`decision_logs/requests.jsonl` logs request ID, arrival/prediction timestamps, run/experiment ID, predicted latency, model ID/source, routing policy, selected peer, pool size, reason, inference and timing fields, HTTP status, gateway actual upstream and total times. Times ending `_s` are seconds; `_ms` are milliseconds. `docker compose logs --no-color --no-log-prefix autoscaler` emits JSON events for telemetry, scaling evaluations, start/stop, drains and failures. Existing backend per-instance CSV files are unchanged. k6 summary/raw metrics remain the source for client-observed p50/p95/p99, throughput and error rate across A/B/C. Gateway request IDs are not currently identical to backend UUIDs: do not join by timestamp alone or claim exact per-request backend prediction error. If exact backend-label pairing is needed, agree on a minimal correlation ID change in the common app and use a new shared image version in all systems.

```powershell
docker compose --env-file ../.env logs --no-color --no-log-prefix autoscaler | Set-Content -Encoding utf8 decision_logs/scaling.jsonl
python tools/analyze_decisions.py decision_logs/requests.jsonl --run-id C-dev-001
```

`inference_ms` measures existing preprocessing + model prediction inside adapter; `feature_build_ms` measures feature assembly; `server_ms` measures server handling before response serialization. `rpc_ms` covers client JSON serialization, UDS connection/reuse, request/response exchange, sidecar scheduling and computation, and decode. `rpc_residual_ms = rpc_ms - server_ms` is an estimate of everything outside measured server application time, **not pure socket transit**. `pre_route_ms` covers access phase observation, inference, policy and reservation; excludes later balancer/upstream work and logging. Lua uses Linux monotonic nanosecond clock when available; fallback to ngx millisecond clock is flagged and excluded from sub-ms conclusions. Use p50, p95, p99, coverage, failures, timeouts, all-request overhead, cold/warm runs and load-dependent behavior. The `<1 ms` target is not validated. A 5ms fallback deadline is not the target; setting it to 1ms does not prove faster inference. Benchmark off vs synthetic vs real model in shadow mode; compare to no-inference routing. No final results from synthetic mode.

## k6 and research comparisons

Use the same 23 existing JS scripts and `SYSTEM_TYPE=system-c` with the original URL http://localhost:3000. For example from `load-tests`:

```powershell
New-Item -ItemType Directory -Force results | Out-Null
k6 run -e SYSTEM_TYPE=system-c -e BASE_URL=http://localhost:3000 -e TEST_TOOL=k6 --out json=results/C_Exp_01_metrics.json --summary-export=results/C_Exp_01_summary.json Exp_01.js
```

Recommended runs: A static; B reactive; C off (2 fixed, RR); C shadow (model predictions but both flags off); C routing only; C scaling only; C full. C off/shadow are ablations, not replacements for the two established baselines. Use clean database states, equivalent images, host limits, workload stages, repetitions, identical k6 client configuration, randomized run ordering where practical, documented sidecar overhead. Measure resource-seconds and active-instance time as well as response distributions; do not claim improvements from added capacity alone. Extra C health/metrics polls can change backend rolling metrics, so audit monitoring effects. C proxy config retains paths, headers, ports and timeouts from common config, but disables upstream retries and removes internal gateway error redirect to preserve reservation/log context. This is an intentional availability/measurement behavior difference; verify failure behavior and harmonize proxy error/retry settings in a separate, documented sensitivity test if needed. Original A/B code is not modified by this package.

## Validation performed here

- YAML parse and service/standby/UDS isolation checks.
- JavaScript syntax, Python syntax, Lua syntax via LuaTeX compiler.
- Six Node policy tests, six mocked access-phase Lua assertions, and three real local UDS HTTP tests including two requests on a persistent connection and missing model returning 503.
- No Docker/OpenResty runtime available here; nginx config execution, live Docker scaling, actual model contract/accuracy, latency target and load tests remain unverified. Do not treat the starter as production-ready or final experimental evidence.
