
param(
    [Parameter(Mandatory = $true)]
    [ValidateRange(1, 23)]
    [int]$Experiment,

    [Parameter(Mandatory = $true)]
    [ValidateSet("a", "b")]
    [string]$System,

    [switch]$WhatIf
)

# Project root = location of this script
$ProjectRoot = $PSScriptRoot

# Build source and destination paths
$SystemFolder = "system-$System"

$Source = Join-Path $ProjectRoot "$SystemFolder\experiment_logs\raw"

$Destination = Join-Path $ProjectRoot "raw-data\logfiles\$System\exp$Experiment"

Write-Host "Experiment : Exp_$Experiment"
Write-Host "System     : System $($System.ToUpper())"
Write-Host "Source     : $Source"
Write-Host "Destination: $Destination`n"

# Check source folder
if (-not (Test-Path $Source)) {
    Write-Error "Source folder does not exist: $Source"
    exit 1
}

# Get CSV and LOG files
$Files = Get-ChildItem -Path $Source -File |
    Where-Object { $_.Extension -in @(".csv", ".log") }

if ($Files.Count -eq 0) {
    Write-Warning "No CSV or LOG files found. Nothing to move."
    exit 0
}

# Prevent accidental overwriting
$Conflicts = @(
    $Files | Where-Object {
        Test-Path (Join-Path $Destination $_.Name)
    }
)

if ($Conflicts.Count -gt 0) {
    Write-Error "Destination already contains files with these names:"
    $Conflicts | Select-Object -ExpandProperty Name
    Write-Host "No files were moved. Resolve the conflicts first."
    exit 1
}

# Create destination folder
New-Item -ItemType Directory -Force -Path $Destination |
    Out-Null

# Move files
foreach ($File in $Files) {
    Move-Item -LiteralPath $File.FullName `
              -Destination $Destination `
              -WhatIf:$WhatIf
}

if ($WhatIf) {
    Write-Host "`nPreview completed. No files were moved."
}
else {
    Write-Host "`nSuccessfully moved $($Files.Count) files."
}
