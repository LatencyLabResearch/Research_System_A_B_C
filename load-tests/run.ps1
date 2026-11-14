<#
.SYNOPSIS   Run a k6 experiment using settings from .env and save results in ..\raw-data
.EXAMPLE    .\run.ps1 01
.EXAMPLE    .\run.ps1 Exp_05
.EXAMPLE    .\run.ps1 03 --vus 5 --duration 10s     # quick smoke test (extra args go to k6)
.EXAMPLE    .\run.ps1 all                           # back-to-back, NO reset between runs
#>
param(
  [Parameter(Mandatory = $true, Position = 0)][string]$Experiment,
  [Parameter(ValueFromRemainingArguments = $true)][string[]]$K6Args
)

$here = Split-Path -Parent$MyInvocation.MyCommand.Path
$envFile = Join-Path$here '.env'

if (-not (Test-Path $envFile)) { Write-Error ".env not found at $envFile"; exit 1 }
if (-not (Get-Command k6 -ErrorAction SilentlyContinue)) { Write-Error "k6 is not installed or not in PATH"; exit 1 }

# Load .env into process environment
Get-Content $envFile | ForEach-Object {
  $line =$_.Trim()
  if ($line -and -not$line.StartsWith('#') -and $line.Contains('=')) {$k, $v =$line.Split('=', 2)
    [Environment]::SetEnvironmentVariable($k.Trim(),$v.Trim().Trim('"').Trim("'"), 'Process')
  }
}

# Resolve target raw-data base path (defaults to ..\raw-data relative to script location)
$rawDataDir = if ($env:RAW_DATA_DIR) {$env:RAW_DATA_DIR } else { '..\raw-data' }
if (-not [IO.Path]::IsPathRooted($rawDataDir)) {$rawDataDir = Join-Path $here$rawDataDir }

# Determine system type subfolder ('a' or 'b')
$systemType = if ($env:SYSTEM_TYPE) {$env:SYSTEM_TYPE.ToLower().Replace('system-', '') } else { 'a' }

# Results target folder: ..\raw-data\results\<systemType>
$resultsDir = Join-Path$rawDataDir "results\$systemType"
New-Item -ItemType Directory -Force -Path $resultsDir | Out-Null

$jsonExt  = if ($env:JSON_GZIP -eq 'true') { 'json.gz' } else { 'json' }$cooldown = if ($env:COOLDOWN_SECONDS) { [int]$env:COOLDOWN_SECONDS } else { 0 }

Write-Host "SYSTEM_TYPE = $systemType | BASE_URL = $env:BASE_URL \vert{} RAW_DATA_DIR =$rawDataDir"

if ($Experiment -eq 'all') {
  $scripts = Get-ChildItem -Path$here -Filter 'Exp_*.js' | Sort-Object Name
} else {
  $num = ($Experiment -replace '[^0-9]', '').PadLeft(2, '0')$scripts = Get-Item (Join-Path $here "Exp_$num.js") -ErrorAction Stop
}

$i = 0
foreach ($s in $scripts) {$i++

  if ($i -gt 1 -and$cooldown -gt 0) {
    Write-Host "`nCooling down for $cooldown s ..." -ForegroundColor Yellow
    Start-Sleep -Seconds $cooldown
  }

  # Extract experiment identifier (e.g., exp1 from Exp_01)
  $expNum = ($s.BaseName -replace '[^0-9]', '').TrimStart('0')
  if ([string]::IsNullOrWhiteSpace($expNum)) { $expNum = "1" }
  $expFolder = "exp$expNum"

  # Logfiles target folder: ..\raw-data\logfiles\<systemType>\<expFolder>
  $logDir = Join-Path $rawDataDir "logfiles\$systemType\$expFolder"
  New-Item -ItemType Directory -Force -Path $logDir | Out-Null

  $stamp   = Get-Date -Format 'yyyyMMdd_HHmmss'
  $base    = "{0}_{1}_{2}" -f $s.BaseName, $systemType, $stamp
  $rawFile = Join-Path $resultsDir "$base.$jsonExt"          # k6 metric outputs
  $sumFile = Join-Path $resultsDir "${base}_summary.json"    # aggregated summary

  Write-Host "`n=== Running $($s.Name) ===" -ForegroundColor Cyan
  Write-Host "Results Dir : $resultsDir"
  Write-Host "Logfiles Dir: $logDir"
  Write-Host "Raw results : $rawFile"
  Write-Host "Summary     : $sumFile"

  # Run k6
  & k6 run --out "json=$rawFile" --summary-export $sumFile @K6Args $s.FullName
  $code =$LASTEXITCODE

  if ($code -eq 99)    { Write-Host "Finished: some thresholds failed (results are still saved)." -ForegroundColor Yellow }
  elseif ($code -ne 0) { Write-Host "k6 exited with code $code" -ForegroundColor Red }
  else                 { Write-Host "Finished OK." -ForegroundColor Green }
}