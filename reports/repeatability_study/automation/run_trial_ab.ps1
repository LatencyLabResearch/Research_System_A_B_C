param(
    [Parameter(Mandatory=$true)]
    [ValidateSet("system-a", "system-b")]
    [string]$System,

    [Parameter(Mandatory=$true)]
    [ValidateSet(19, 20, 21)]
    [int]$Experiment
)

$ErrorActionPreference = "Stop"

$root = (Resolve-Path "$PSScriptRoot\..\..\..").Path
$studyRoot = "$root\reports\repeatability_study"

$trialDir = "$studyRoot\$System\exp$Experiment\trial_03"
$runId = Get-Date -Format "yyyyMMdd-HHmmss"
$systemLetter = $System.Substring($System.Length - 1)
$dbName = "research_${systemLetter}_exp${Experiment}_t3_" +
    (Get-Date -Format "yyyyMMdd_HHmmss")

$label = "System " + $systemLetter.ToUpper()
$experimentId = "Exp-$Experiment"

if ($System -eq "system-a") {
    $instances = 1..3
    $baseInstances = 1..3
} else {
    $instances = 1..5
    $baseInstances = 1..2
}

function Invoke-Compose {
    & docker compose @composeArgs @args

    if ($LASTEXITCODE -ne 0) {
        throw "Docker Compose command failed: $args"
    }
}

# -------------------------------------------------
# 1. Safety checks
# -------------------------------------------------

if (Get-ChildItem $trialDir -Force) {
    throw "Trial directory is not empty: $trialDir"
}

if (docker ps -q) {
    throw "Other containers are running. Stop them first."
}

Set-Location "$root\$System"

if (Get-ChildItem ".\experiment_logs" -Recurse -File) {
    throw "Existing request logs detected. Archive them first."
}

# -------------------------------------------------
# 2. Prepare original configuration
# -------------------------------------------------

$configMap = @{
    "system-a-19" = "config.exp19-fresh-20261219-103736.env"
    "system-a-20" = "config.exp20-fresh-20261219-141254.env"
    "system-b-19" = "config.exp19-fresh-20261219-110420.env"
    "system-b-20" = "config.exp20-fresh-20261219-144227.env"
}

"POSTGRES_DB=$dbName" |
    Set-Content "$trialDir\database_config.env" -Encoding ASCII

$composeArgs = @("--env-file", "$root\.env")

$key = "$System-$Experiment"

if ($configMap.ContainsKey($key)) {
    $composeArgs += @(
        "--env-file",
        "$root\$System\$($configMap[$key])"
    )
}

$composeArgs += @(
    "--env-file",
    "$trialDir\database_config.env"
)

$env:POSTGRES_DB = $dbName

$resolved = Invoke-Compose config --format json |
    Out-String |
    ConvertFrom-Json

$app = $resolved.services.instance1
$pg = $resolved.services.postgres
$lb = $resolved.services.nginx

# Verify established experimental resource settings.

if (
    $app.image -ne "vipusa/research-common-app:1.0.2" -or
    [double]$app.cpus -ne 0.5 -or
    [long]$app.mem_limit -ne 536870912 -or
    [double]$app.environment.ALLOCATED_CORES -ne 0.5 -or
    [int]$app.environment.DB_POOL_SIZE -ne 10 -or
    [double]$pg.cpus -ne 1.0 -or
    [long]$pg.mem_limit -ne 1073741824 -or
    [double]$lb.cpus -ne 0.5 -or
    [long]$lb.mem_limit -ne 268435456 -or
    $pg.environment.POSTGRES_DB -ne $dbName -or
    $app.environment.DB_NAME -ne $dbName
) {
    throw "Configuration mismatch. Do not proceed."
}

if ($System -eq "system-b") {
    if ($resolved.services.autoscaler.image -ne
        "vipusa/research-autoscaler:1.0.0") {
        throw "Autoscaler image mismatch."
    }
}

Write-Host "Configuration verified" -ForegroundColor Green
Write-Host "System: $label"
Write-Host "Experiment: $experimentId"
Write-Host "Database: $dbName"
Write-Host "Results: $trialDir"

# -------------------------------------------------
# 3. Create and initialize fresh database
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

Invoke-Compose up -d --no-build --pull never

Start-Sleep -Seconds 30

# -------------------------------------------------
# 4. Verify initial container and database state
# -------------------------------------------------

foreach ($instance in $baseInstances) {

    $health = docker inspect `
        --format '{{.State.Health.Status}}' `
        "$System-instance$instance"

    if ($LASTEXITCODE -ne 0 -or $health -ne "healthy") {
        throw "Instance $instance is not healthy."
    }
}

if ($System -eq "system-b") {

    foreach ($instance in 3..5) {

        $running = docker inspect `
            --format '{{.State.Running}}' `
            "$System-instance$instance"

        if ($LASTEXITCODE -ne 0 -or $running -ne "false") {
            throw "Standby instance $instance is not stopped."
        }
    }
}

$sql = "SELECT (SELECT COUNT(*) FROM users) AS users, (SELECT COUNT(*) FROM orders) AS orders;"

$initialCounts = Invoke-Compose exec -T postgres `
    psql -U $dbUser -d $dbName -Atc $sql

if (($initialCounts -join "").Trim() -ne "20|10000") {
    throw "Unexpected initial database state."
}

Invoke-Compose exec -T postgres `
    psql -U $dbUser -d $dbName -c $sql |
    Out-File "$trialDir\initial_database_state.txt" -Encoding UTF8

$httpStatus = curl.exe -s -o NUL -w "%{http_code}" `
    http://localhost:3000/api/users/1

if ($httpStatus -ne "200") {
    throw "API health check failed."
}

Invoke-Compose ps -a |
    Out-File "$trialDir\initial_container_state.txt" -Encoding UTF8

$config = @"
System=$label
Experiment=$experimentId
Trial=3
RunID=$runId
APP_IMAGE=$($app.image)
APP_CPUS=$($app.cpus)
APP_MEM_BYTES=$($app.mem_limit)
APP_ALLOCATED_CORES=$($app.environment.ALLOCATED_CORES)
APP_DB_POOL_SIZE=$($app.environment.DB_POOL_SIZE)
PG_CPUS=$($pg.cpus)
PG_MEM_BYTES=$($pg.mem_limit)
LB_CPUS=$($lb.cpus)
LB_MEM_BYTES=$($lb.mem_limit)
POSTGRES_DB=$dbName
"@

$config | Set-Content "$trialDir\experiment_config.txt"

docker image inspect $app.image --format "{{.Id}}" |
    Set-Content "$trialDir\application_image_id.txt"

if ($System -eq "system-b") {

    "AUTOSCALER_IMAGE=$($resolved.services.autoscaler.image)" |
        Add-Content "$trialDir\experiment_config.txt"

    docker image inspect $resolved.services.autoscaler.image `
        --format "{{.Id}}" |
        Set-Content "$trialDir\autoscaler_image_id.txt"
}

Get-FileHash "$root\load-tests\Exp_$Experiment.js" |
    Format-List |
    Out-File "$trialDir\workload_hash.txt"

# -------------------------------------------------
# 5. Execute the experiment
# -------------------------------------------------

$startTime = (Get-Date).ToUniversalTime().ToString("o")

k6 run `
    -e "SYSTEM_TYPE=$System" `
    -e BASE_URL=http://localhost:3000 `
    -e TEST_TOOL=k6 `
    --summary-export "$trialDir\k6_summary.json" `
    "$root\load-tests\Exp_$Experiment.js"

$k6ExitCode = $LASTEXITCODE
$endTime = (Get-Date).ToUniversalTime().ToString("o")

[ordered]@{
    System       = $label
    Experiment   = $experimentId
    Trial        = 3
    RunID        = $runId
    StartTimeUTC = $startTime
    EndTimeUTC   = $endTime
    K6ExitCode   = $k6ExitCode
} | ConvertTo-Json |
    Set-Content "$trialDir\experiment_timing.json"

# -------------------------------------------------
# 6. Collect experimental evidence
# -------------------------------------------------

$backendServices = @(
    $instances | ForEach-Object { "instance$_" }
)

Invoke-Compose logs --no-color --timestamps @backendServices |
    Out-File "$trialDir\backend_logs.txt" -Encoding UTF8

Invoke-Compose logs --no-color --timestamps postgres |
    Out-File "$trialDir\postgres_logs.txt" -Encoding UTF8

if ($System -eq "system-b") {

    Invoke-Compose logs --no-color --timestamps autoscaler |
        Out-File "$trialDir\autoscaler_logs.txt" -Encoding UTF8
}

Invoke-Compose exec -T postgres `
    psql -U $dbUser -d $dbName -c $sql |
    Out-File "$trialDir\final_database_state.txt" -Encoding UTF8

Invoke-Compose ps -a |
    Out-File "$trialDir\final_container_state.txt" -Encoding UTF8

$containerStatus = foreach ($instance in $instances) {

    docker inspect `
        --format '{{.Name}} | OOMKilled={{.State.OOMKilled}} | ExitCode={{.State.ExitCode}}' `
        "$System-instance$instance"
}

$containerStatus |
    Out-File "$trialDir\container_exit_status.txt" -Encoding UTF8

Copy-Item ".\experiment_logs" `
    -Destination "$trialDir\raw_logs" `
    -Recurse -ErrorAction Stop

# -------------------------------------------------
# 7. Stop containers and preserve final raw logs
# -------------------------------------------------

Invoke-Compose down

Move-Item ".\experiment_logs\raw" `
    -Destination "$trialDir\raw_after_shutdown" `
    -ErrorAction Stop

New-Item -ItemType Directory `
    -Path ".\experiment_logs\raw" `
    -Force | Out-Null

Remove-Item Env:\POSTGRES_DB -ErrorAction SilentlyContinue

# -------------------------------------------------
# 8. Filter and validate request records
# -------------------------------------------------

$totalRequests = 0

$startUTC = [DateTimeOffset]$startTime
$endUTC = [DateTimeOffset]$endTime

foreach ($instance in $instances) {

    $source = "$trialDir\raw_after_shutdown\request-instance-$instance.csv"

    if (!(Test-Path $source)) {
        continue
    }

    $filtered = @(
        Import-Csv $source | Where-Object {
            $_.experiment_id -eq $experimentId -and
            $_.system_type -eq $System -and
            ([DateTimeOffset]$_.timestamp -ge $startUTC) -and
            ([DateTimeOffset]$_.timestamp -le $endUTC)
        }
    )

    if ($filtered.Count -gt 0) {

        $filtered |
            Export-Csv "$trialDir\actual_instance$instance.csv" `
                -NoTypeInformation
    }

    $totalRequests += $filtered.Count

    Write-Host "Instance $instance : $($filtered.Count) requests"
}

if (!(Test-Path "$trialDir\k6_summary.json")) {
    throw "k6 summary is missing. Inspect collected evidence."
}

$summary = Get-Content "$trialDir\k6_summary.json" `
    -Raw | ConvertFrom-Json

$requests = $summary.metrics.http_reqs

if ($requests.PSObject.Properties.Name -contains "values") {
    $requests = $requests.values
}

$expectedRequests = $requests.count

[ordered]@{
    System = $label
    Experiment = $experimentId
    Trial = 3
    K6Requests = $expectedRequests
    BackendRecords = $totalRequests
    Difference = ($expectedRequests - $totalRequests)
    K6ExitCode = $k6ExitCode
} | ConvertTo-Json |
    Set-Content "$trialDir\runtime_validation.json"

# -------------------------------------------------
# 9. Print completion report
# -------------------------------------------------

Write-Host "`n========== EXPERIMENT FINISHED ==========" -ForegroundColor Green

Write-Host "System: $label"
Write-Host "Experiment: $experimentId"
Write-Host "Trial: 3"
Write-Host "k6 requests: $expectedRequests"
Write-Host "Backend records: $totalRequests"
Write-Host "Difference: $($expectedRequests - $totalRequests)"
Write-Host "k6 exit code: $k6ExitCode"
Write-Host "Results directory: $trialDir"

if ($totalRequests -ne $expectedRequests) {
    Write-Warning "Request count mismatch requires investigation."
}

if ($k6ExitCode -ne 0) {
    Write-Warning "Non-zero k6 exit code. Review test output."
}

Get-Content "$trialDir\initial_database_state.txt"
Get-Content "$trialDir\final_database_state.txt"

Get-ChildItem $trialDir -File |
    Select-Object Name, Length

Set-Location $root