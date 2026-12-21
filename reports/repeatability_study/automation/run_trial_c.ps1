param(
    [Parameter(Mandatory=$true)]
    [ValidateSet(19, 20, 21)]
    [int]$Experiment
)

$ErrorActionPreference = "Stop"

$root = (Resolve-Path "$PSScriptRoot\..\..\..").Path
$studyRoot = "$root\reports\repeatability_study"

$trialDir = "$studyRoot\system-c\exp$Experiment\trial_03"
$previousTrial = "$studyRoot\system-c\exp$Experiment\trial_02"

$runId = Get-Date -Format "yyyyMMdd-HHmmss"

$dbName = "research_c_exp${Experiment}_t3_" +
    (Get-Date -Format "yyyyMMdd_HHmmss")

$cRunId = "C-exp${Experiment}-fresh-full-trial3-$runId"
$experimentId = "Exp-$Experiment"

$python = "$root\.venv-system-c\Scripts\python.exe"

function Invoke-Compose {

    & docker compose @composeArgs @args

    if ($LASTEXITCODE -ne 0) {
        throw "Docker Compose failed: $args"
    }
}

# -------------------------------------------------
# 1. Safety checks
# -------------------------------------------------

if (Get-ChildItem $trialDir -Force) {
    throw "Trial directory is not empty."
}

if (docker ps -q) {
    throw "Other containers are running."
}

Set-Location "$root\system-c"

if (Get-ChildItem ".\experiment_logs" -Recurse -File) {
    throw "Existing backend request logs detected."
}

if (Get-ChildItem ".\decision_logs" -Recurse -File |
    Where-Object { $_.Length -gt 0 }) {

    throw "Existing decision logs detected."
}

if (!(Test-Path $python)) {
    throw "System C Python environment not found."
}

# -------------------------------------------------
# 2. Reuse previous experimental configuration
# -------------------------------------------------

$originalConfig = "$previousTrial\experiment_config.env"

if (!(Test-Path $originalConfig)) {
    $originalConfig =
        "$previousTrial\original_experiment_config.env"
}

if (!(Test-Path $originalConfig)) {
    throw "Previous configuration not found."
}

Copy-Item $originalConfig `
    "$trialDir\original_experiment_config.env"

@"
POSTGRES_DB=$dbName
C_RUN_ID=$cRunId
C_MODEL_VARIANT=CU
"@ | Set-Content `
    "$trialDir\runtime_overrides.env" -Encoding ASCII

$composeArgs = @(
    "--env-file", "$root\.env",
    "--env-file", $originalConfig,
    "--env-file", "$trialDir\runtime_overrides.env"
)

$env:POSTGRES_DB = $dbName
$env:C_RUN_ID = $cRunId
$env:C_MODEL_VARIANT = "CU"

$resolved = Invoke-Compose config --format json |
    Out-String |
    ConvertFrom-Json

$app = $resolved.services.instance1
$pg = $resolved.services.postgres
$lb = $resolved.services.nginx

$gateway = $lb.environment
$inference = $resolved.services.inference.environment
$autoscaler = $resolved.services.autoscaler.environment

# -------------------------------------------------
# 3. Verify resource allocation
# -------------------------------------------------

if (
    $app.image -ne "research-common-app:system-c-telemetry-v1" -or
    [double]$app.cpus -ne 0.5 -or
    [long]$app.mem_limit -ne 536870912 -or
    [double]$app.environment.ALLOCATED_CORES -ne 0.5 -or
    [int]$app.environment.DB_POOL_SIZE -ne 10 -or
    [double]$pg.cpus -ne 1.0 -or
    [long]$pg.mem_limit -ne 1073741824 -or
    [double]$lb.cpus -ne 0.5 -or
    [long]$lb.mem_limit -ne 268435456 -or
    [double]$resolved.services.inference.cpus -ne 2.0 -or
    [long]$resolved.services.inference.mem_limit -ne 536870912 -or
    $pg.environment.POSTGRES_DB -ne $dbName -or
    $app.environment.DB_NAME -ne $dbName
) {
    throw "Resource or database configuration mismatch."
}

# Verify essential ML settings

if (
    $gateway.C_INFERENCE_MODE -ne "model" -or
    $gateway.C_MODEL_VARIANT -ne "CU" -or
    $gateway.C_FEATURE_MAPPING_MODE -ne "reference_backend_experimental" -or
    $gateway.C_REFERENCE_BACKEND_ID -ne "instance1" -or
    $gateway.C_ROUTING_ENABLED -ne "1" -or
    $gateway.C_SCALING_ENABLED -ne "1" -or
    $gateway.C_ROUTING_THRESHOLD_MS -ne "250" -or
    $gateway.C_RPC_TIMEOUT_MS -ne "50" -or
    $inference.C_INFERENCE_WORKERS -ne "2" -or
    $inference.C_INFERENCE_MAX_CONCURRENCY -ne "1" -or
    $inference.C_INFERENCE_QUEUE_CAPACITY -ne "2" -or
    $inference.C_INFERENCE_IMPLEMENTATION -ne "single_row" -or
    $autoscaler.C_SCALE_UP_MS -ne "400" -or
    $autoscaler.C_SCALE_DOWN_MS -ne "150"
) {
    throw "ML configuration mismatch."
}

# Compare all recorded previous ML environment settings

$previousResolved = "$previousTrial\resolved_ml_config.json"

if (Test-Path $previousResolved) {

    $old = Get-Content $previousResolved -Raw |
        ConvertFrom-Json

    $current = @{
        Gateway = $gateway
        Inference = $inference
        Autoscaler = $autoscaler
    }

    foreach ($group in @(
        "Gateway", "Inference", "Autoscaler"
    )) {

        foreach ($property in $old.$group.PSObject.Properties) {

            if ($property.Name -eq "C_RUN_ID") {
                continue
            }

            $currentValue = $current[$group].PSObject.Properties[
                $property.Name
            ].Value

            if ([string]$currentValue -ne [string]$property.Value) {
                throw "Previous ML setting mismatch: $group/$($property.Name)"
            }
        }
    }
}

[ordered]@{
    RunID = $cRunId
    Database = $dbName
    Gateway = $gateway
    Inference = $inference
    Autoscaler = $autoscaler
} | ConvertTo-Json -Depth 10 |
    Set-Content "$trialDir\resolved_ml_config.json"

# -------------------------------------------------
# 4. Verify model artifact
# -------------------------------------------------

$modelPath = "$root\ml\final_ml_delivery\models\combined_ab\unseen_experiments\model.joblib"

$expectedHash = "D15A490ADD0D39D3489A9F61861E8ADEC9C8812E12E8597636314B06D5B250B8"

$modelHash = Get-FileHash $modelPath -Algorithm SHA256

if ($modelHash.Hash -ne $expectedHash) {
    throw "Unexpected ML model artifact hash."
}

$modelHash |
    Format-List |
    Out-File "$trialDir\model_hash.txt"

Write-Host "ML configuration verified" -ForegroundColor Green
Write-Host "Model hash verified" -ForegroundColor Green
Write-Host "Experiment: $experimentId"
Write-Host "Run ID: $cRunId"
Write-Host "Database: $dbName"
Write-Host "Results: $trialDir"

# -------------------------------------------------
# 5. Start PostgreSQL and create empty database
# -------------------------------------------------

Invoke-Compose up -d --no-build --pull never --wait postgres

$dbUser = $pg.environment.POSTGRES_USER

$dbExists = Invoke-Compose exec -T postgres `
    psql -U $dbUser -d postgres -Atc `
    "SELECT 1 FROM pg_database WHERE datname='$dbName';"

if (($dbExists -join "").Trim() -ne "1") {

    Invoke-Compose exec -T postgres `
        createdb -U $dbUser $dbName
}

# -------------------------------------------------
# 6. Create standby containers without starting them
# -------------------------------------------------

Invoke-Compose up --no-start --no-build --pull never `
    instance3 instance4 instance5

Invoke-Compose up -d --no-build --pull never `
    instance1 instance2 inference nginx autoscaler

Start-Sleep -Seconds 30

# -------------------------------------------------
# 7. Verify initial database state
# -------------------------------------------------

$sql = "SELECT (SELECT COUNT(*) FROM users) AS users, (SELECT COUNT(*) FROM orders) AS orders;"

$initialCounts = Invoke-Compose exec -T postgres `
    psql -U $dbUser -d $dbName -Atc $sql

if (($initialCounts -join "").Trim() -ne "20|10000") {
    throw "Unexpected initial database state."
}

Invoke-Compose exec -T postgres `
    psql -U $dbUser -d $dbName -c $sql |
    Out-File "$trialDir\initial_database_state.txt" `
        -Encoding UTF8

# Verify mounted model inside inference container

$mountedHash = Invoke-Compose exec -T inference `
    sha256sum /bundle/model.joblib

$mountedHash |
    Set-Content "$trialDir\mounted_model_hash.txt"

if (($mountedHash -join "") -notmatch $expectedHash) {
    throw "Mounted model artifact mismatch."
}

# -------------------------------------------------
# 8. Preflight API and ML prediction verification
# -------------------------------------------------

foreach ($i in 1..10) {

    $httpStatus = curl.exe -s -o NUL -w "%{http_code}" `
        http://localhost:3000/api/users/1

    if ($httpStatus -ne "200") {
        throw "Preflight API request failed."
    }

    Start-Sleep -Milliseconds 500
}

Start-Sleep -Seconds 3

if (!(Test-Path ".\decision_logs\requests.jsonl")) {
    throw "Gateway decision log is missing."
}

Copy-Item ".\decision_logs\requests.jsonl" `
    "$trialDir\preflight_decisions.jsonl"

$preflight = @(
    Get-Content "$trialDir\preflight_decisions.jsonl" |
        Where-Object { $_.Trim() -ne "" } |
        ForEach-Object { $_ | ConvertFrom-Json } |
        Where-Object {
            $_.run_id -eq $cRunId -and
            $_.source -eq "model"
        }
)

if ($preflight.Count -eq 0) {
    throw "No successful model prediction during preflight."
}

$preflight |
    Export-Csv "$trialDir\preflight_predictions.csv" `
        -NoTypeInformation

Write-Host "Preflight model predictions: $($preflight.Count)"

foreach ($instance in 1..2) {

    $health = docker inspect `
        --format '{{.State.Health.Status}}' `
        "system-c-instance$instance"

    if ($LASTEXITCODE -ne 0 -or $health -ne "healthy") {
        throw "Base instance is not healthy."
    }
}

foreach ($instance in 3..5) {

    $running = docker inspect `
        --format '{{.State.Running}}' `
        "system-c-instance$instance"

    if ($LASTEXITCODE -ne 0 -or $running -ne "false") {
        throw "Unexpected active standby before experiment."
    }
}

Invoke-Compose ps -a |
    Out-File "$trialDir\initial_container_state.txt" `
        -Encoding UTF8

# -------------------------------------------------
# 9. Save image IDs and resource configuration
# -------------------------------------------------

$imageIds = foreach ($service in @(
    "instance1", "autoscaler", "inference"
)) {

    $containerId = Invoke-Compose ps -q $service

    docker inspect --format '{{.Image}}' $containerId
}

$imageIds |
    Set-Content "$trialDir\docker_image_ids.txt"

$oldImagePath = "$previousTrial\docker_image_ids.txt"

if (Test-Path $oldImagePath) {

    $oldImageIds = @(
        [regex]::Matches(
            (Get-Content $oldImagePath -Raw),
            "sha256:[a-fA-F0-9]{64}"
        ) | ForEach-Object { $_.Value }
    )

    if ($oldImageIds.Count -eq 3) {

        if (Compare-Object `
            ($oldImageIds | Sort-Object) `
            ($imageIds | Sort-Object)) {

            throw "Previous and current Docker image IDs differ."
        }
    }
}

@"
APP_IMAGE=$($app.image)
APP_CPUS=$($app.cpus)
APP_MEM_BYTES=$($app.mem_limit)
APP_ALLOCATED_CORES=$($app.environment.ALLOCATED_CORES)
APP_DB_POOL_SIZE=$($app.environment.DB_POOL_SIZE)
PG_CPUS=$($pg.cpus)
PG_MEM_BYTES=$($pg.mem_limit)
LB_CPUS=$($lb.cpus)
LB_MEM_BYTES=$($lb.mem_limit)
"@ | Set-Content "$trialDir\common_config.txt"

Get-Content $originalConfig |
    Where-Object {
        $_ -notmatch '^(POSTGRES_DB|C_RUN_ID|C_MODEL_VARIANT)='
    } |
    Set-Content "$trialDir\experiment_config.env" -Encoding ASCII

Get-Content "$trialDir\runtime_overrides.env" |
    Add-Content "$trialDir\experiment_config.env" -Encoding ASCII

Get-FileHash "$root\load-tests\Exp_$Experiment.js" |
    Format-List |
    Out-File "$trialDir\workload_hash.txt"

# -------------------------------------------------
# 10. Execute k6 experiment
# -------------------------------------------------

$startTime = (Get-Date).ToUniversalTime().ToString("o")

k6 run `
    -e SYSTEM_TYPE=system-c `
    -e BASE_URL=http://localhost:3000 `
    -e TEST_TOOL=k6 `
    --summary-export "$trialDir\k6_summary.json" `
    "$root\load-tests\Exp_$Experiment.js"

$k6ExitCode = $LASTEXITCODE
$endTime = (Get-Date).ToUniversalTime().ToString("o")

[ordered]@{
    System = "System C"
    Experiment = $experimentId
    Trial = 3
    RunID = $cRunId
    StartTimeUTC = $startTime
    EndTimeUTC = $endTime
    K6ExitCode = $k6ExitCode
} | ConvertTo-Json |
    Set-Content "$trialDir\experiment_timing.json"

# -------------------------------------------------
# 11. Collect experimental evidence
# -------------------------------------------------

Invoke-Compose ps -a |
    Out-File "$trialDir\post_experiment_container_state.txt" `
        -Encoding UTF8

Invoke-Compose logs --no-color --timestamps `
    instance1 instance2 instance3 instance4 instance5 |
    Out-File "$trialDir\backend_logs.txt" -Encoding UTF8

Invoke-Compose logs --no-color --timestamps autoscaler |
    Out-File "$trialDir\autoscaler_full.txt" -Encoding UTF8

Invoke-Compose logs --no-color --timestamps `
    --since $startTime autoscaler |
    Out-File "$trialDir\autoscaler_logs.txt" -Encoding UTF8

Invoke-Compose logs --no-color --timestamps inference |
    Out-File "$trialDir\inference_logs.txt" -Encoding UTF8

Invoke-Compose logs --no-color --timestamps postgres |
    Out-File "$trialDir\postgres_logs.txt" -Encoding UTF8

Invoke-Compose exec -T postgres `
    psql -U $dbUser -d $dbName -c $sql |
    Out-File "$trialDir\final_database_state.txt" `
        -Encoding UTF8

Invoke-Compose ps -a |
    Out-File "$trialDir\final_container_state.txt" `
        -Encoding UTF8

$containerStatus = foreach ($instance in 1..5) {

    docker inspect `
        --format '{{.Name}} | OOMKilled={{.State.OOMKilled}} | ExitCode={{.State.ExitCode}}' `
        "system-c-instance$instance"
}

$containerStatus |
    Out-File "$trialDir\container_exit_status.txt" `
        -Encoding UTF8

Copy-Item ".\experiment_logs" `
    -Destination "$trialDir\raw_logs" `
    -Recurse -ErrorAction Stop

# -------------------------------------------------
# 12. Shut down and archive logs
# -------------------------------------------------

Invoke-Compose down

Move-Item ".\experiment_logs\raw" `
    "$trialDir\raw_after_shutdown" `
    -ErrorAction Stop

Move-Item ".\decision_logs" `
    "$trialDir\decision_logs_after_shutdown" `
    -ErrorAction Stop

New-Item -ItemType Directory `
    -Path ".\experiment_logs\raw" `
    -Force | Out-Null

New-Item -ItemType Directory `
    -Path ".\decision_logs" `
    -Force | Out-Null

Copy-Item `
    "$trialDir\decision_logs_after_shutdown\requests.jsonl" `
    "$trialDir\raw_decisions.jsonl"

Remove-Item Env:\POSTGRES_DB -ErrorAction SilentlyContinue
Remove-Item Env:\C_RUN_ID -ErrorAction SilentlyContinue
Remove-Item Env:\C_MODEL_VARIANT -ErrorAction SilentlyContinue

# -------------------------------------------------
# 13. Python-based data extraction
# -------------------------------------------------

& $python "$PSScriptRoot\extract_c_trial.py" `
    $trialDir $cRunId $experimentId

if ($LASTEXITCODE -ne 0) {
    throw "System C data extraction failed."
}

# -------------------------------------------------
# 14. Evaluate prediction accuracy
# -------------------------------------------------

$actualFiles = @(
    Get-ChildItem $trialDir -File `
        -Filter "actual_instance*.csv" |
        Sort-Object Name |
        Select-Object -ExpandProperty FullName
)

if ($actualFiles.Count -eq 0) {
    throw "No actual backend records available."
}

$utf8 = New-Object System.Text.UTF8Encoding($false)

$accuracyOutput = & $python `
    .\tools\evaluate_predictions.py `
    "$trialDir\predictions.jsonl" `
    @actualFiles `
    --target-column response_time_ms

if ($LASTEXITCODE -ne 0) {
    throw "Prediction evaluation failed."
}

[System.IO.File]::WriteAllText(
    "$trialDir\accuracy.json",
    ($accuracyOutput -join "`n"),
    $utf8
)

# -------------------------------------------------
# 15. Evaluate routing decisions
# -------------------------------------------------

$decisionOutput = & $python `
    .\tools\analyze_decisions.py `
    "$trialDir\predictions.jsonl" `
    --run-id $cRunId `
    --experiment-id $experimentId

if ($LASTEXITCODE -ne 0) {
    throw "Decision analysis failed."
}

[System.IO.File]::WriteAllText(
    "$trialDir\decision_analysis.json",
    ($decisionOutput -join "`n"),
    $utf8
)

# -------------------------------------------------
# 16. Print final experiment results
# -------------------------------------------------

Write-Host "`n========== SYSTEM C COMPLETED ==========" `
    -ForegroundColor Green

Write-Host "Experiment: $experimentId"
Write-Host "Trial: 3"
Write-Host "k6 exit code: $k6ExitCode"

Get-Content "$trialDir\runtime_validation.json"

$accuracy = Get-Content "$trialDir\accuracy.json" `
    -Raw | ConvertFrom-Json

$accuracy |
    Select-Object `
        n,
        mae,
        rmse,
        r2,
        underprediction_rate,
        overprediction_rate,
        backend_actual_records,
        unmatched_prediction_records,
        unmatched_actual_records,
        prediction_coverage |
    Format-List

Get-Content "$trialDir\initial_database_state.txt"
Get-Content "$trialDir\final_database_state.txt"

if ($k6ExitCode -ne 0) {
    Write-Warning "Review k6 thresholds and exit code."
}

Write-Host "Results directory: $trialDir"

Set-Location $root