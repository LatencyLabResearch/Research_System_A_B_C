$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

# =====================================================
# 1. RESEARCH CONFIGURATION
# =====================================================

$systems = @(
    "system_a",
    "system_b",
    "combined_ab"
)

$methods = @(
    "within_experiment",
    "unseen_experiments"
)

$families = @(
    "F2_v2",
    "F3_v2"
)

$algorithms = @(
    "xgboost",
    "random_forest"
)

$size = 100000

$totalConfigurations = (
    $systems.Count *
    $methods.Count *
    $families.Count *
    $algorithms.Count
)

$currentConfiguration = 0

$startTime = Get-Date


# =====================================================
# 2. EXECUTE ALL CONFIGURATIONS
# =====================================================

foreach ($system in $systems) {

    foreach ($method in $methods) {

        foreach ($family in $families) {

            foreach ($algorithm in $algorithms) {

                $currentConfiguration++

                Write-Host ""
                Write-Host "=========================================="
                Write-Host "FEATURE ABLATION"
                Write-Host "=========================================="

                Write-Host "Configuration: $currentConfiguration / $totalConfigurations"

                Write-Host "System: $system"
                Write-Host "Method: $method"
                Write-Host "Feature family: $family"
                Write-Host "Algorithm: $algorithm"
                Write-Host "Training size: $size"

                Write-Host "=========================================="

                python -u .\src\37_feature_ablation.py `
                    --system $system `
                    --method $method `
                    --family $family `
                    --model $algorithm `
                    --size $size

                if ($LASTEXITCODE -ne 0) {

                    throw "Ablation failed: $system / $method / $family / $algorithm"
                }

                Write-Host ""
                Write-Host "Configuration completed successfully."

            }
        }
    }
}


# =====================================================
# 3. FINAL COMPLETION
# =====================================================

$endTime = Get-Date

$duration = $endTime - $startTime

Write-Host ""
Write-Host "=========================================="
Write-Host "ALL FEATURE ABLATION RUNS COMPLETED"
Write-Host "=========================================="

Write-Host "Configurations completed: $currentConfiguration"
Write-Host "Training size: $size"
Write-Host "Start time: $startTime"
Write-Host "End time: $endTime"
Write-Host "Total duration: $duration"

Write-Host "=========================================="