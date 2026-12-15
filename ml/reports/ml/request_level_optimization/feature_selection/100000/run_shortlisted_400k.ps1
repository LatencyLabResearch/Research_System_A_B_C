$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..\..'))

Write-Host "Running combined_ab / unseen_experiments / F2_v2 / random_forest"
python -u .\src\37_feature_ablation.py --system combined_ab --method unseen_experiments --family F2_v2 --model random_forest --size 400000 --variant A00 A04 A14
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running combined_ab / unseen_experiments / F2_v2 / xgboost"
python -u .\src\37_feature_ablation.py --system combined_ab --method unseen_experiments --family F2_v2 --model xgboost --size 400000 --variant A00 A12 A18
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running combined_ab / unseen_experiments / F3_v2 / random_forest"
python -u .\src\37_feature_ablation.py --system combined_ab --method unseen_experiments --family F3_v2 --model random_forest --size 400000 --variant A00 A02 A05 A18
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running combined_ab / unseen_experiments / F3_v2 / xgboost"
python -u .\src\37_feature_ablation.py --system combined_ab --method unseen_experiments --family F3_v2 --model xgboost --size 400000 --variant A00 A04 A14
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running combined_ab / within_experiment / F2_v2 / random_forest"
python -u .\src\37_feature_ablation.py --system combined_ab --method within_experiment --family F2_v2 --model random_forest --size 400000 --variant A00 A04 A17
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running combined_ab / within_experiment / F2_v2 / xgboost"
python -u .\src\37_feature_ablation.py --system combined_ab --method within_experiment --family F2_v2 --model xgboost --size 400000 --variant A00 A14
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running combined_ab / within_experiment / F3_v2 / random_forest"
python -u .\src\37_feature_ablation.py --system combined_ab --method within_experiment --family F3_v2 --model random_forest --size 400000 --variant A00 A10 A11
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running combined_ab / within_experiment / F3_v2 / xgboost"
python -u .\src\37_feature_ablation.py --system combined_ab --method within_experiment --family F3_v2 --model xgboost --size 400000 --variant A00 A05 A09
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running system_a / unseen_experiments / F2_v2 / random_forest"
python -u .\src\37_feature_ablation.py --system system_a --method unseen_experiments --family F2_v2 --model random_forest --size 400000 --variant A00 A02 A05
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running system_a / unseen_experiments / F2_v2 / xgboost"
python -u .\src\37_feature_ablation.py --system system_a --method unseen_experiments --family F2_v2 --model xgboost --size 400000 --variant A00 A11 A12
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running system_a / unseen_experiments / F3_v2 / random_forest"
python -u .\src\37_feature_ablation.py --system system_a --method unseen_experiments --family F3_v2 --model random_forest --size 400000 --variant A00 A17 A19
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running system_a / unseen_experiments / F3_v2 / xgboost"
python -u .\src\37_feature_ablation.py --system system_a --method unseen_experiments --family F3_v2 --model xgboost --size 400000 --variant A00 A14 A15
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running system_a / within_experiment / F2_v2 / random_forest"
python -u .\src\37_feature_ablation.py --system system_a --method within_experiment --family F2_v2 --model random_forest --size 400000 --variant A00 A15 A17
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running system_a / within_experiment / F2_v2 / xgboost"
python -u .\src\37_feature_ablation.py --system system_a --method within_experiment --family F2_v2 --model xgboost --size 400000 --variant A00 A01 A05
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running system_a / within_experiment / F3_v2 / random_forest"
python -u .\src\37_feature_ablation.py --system system_a --method within_experiment --family F3_v2 --model random_forest --size 400000 --variant A00 A07 A09
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running system_a / within_experiment / F3_v2 / xgboost"
python -u .\src\37_feature_ablation.py --system system_a --method within_experiment --family F3_v2 --model xgboost --size 400000 --variant A00 A07 A09
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running system_b / unseen_experiments / F2_v2 / random_forest"
python -u .\src\37_feature_ablation.py --system system_b --method unseen_experiments --family F2_v2 --model random_forest --size 400000 --variant A00 A04 A14
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running system_b / unseen_experiments / F2_v2 / xgboost"
python -u .\src\37_feature_ablation.py --system system_b --method unseen_experiments --family F2_v2 --model xgboost --size 400000 --variant A00 A12 A18
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running system_b / unseen_experiments / F3_v2 / random_forest"
python -u .\src\37_feature_ablation.py --system system_b --method unseen_experiments --family F3_v2 --model random_forest --size 400000 --variant A00 A04 A07
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running system_b / unseen_experiments / F3_v2 / xgboost"
python -u .\src\37_feature_ablation.py --system system_b --method unseen_experiments --family F3_v2 --model xgboost --size 400000 --variant A00 A06 A12
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running system_b / within_experiment / F2_v2 / random_forest"
python -u .\src\37_feature_ablation.py --system system_b --method within_experiment --family F2_v2 --model random_forest --size 400000 --variant A00 A05 A17
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running system_b / within_experiment / F2_v2 / xgboost"
python -u .\src\37_feature_ablation.py --system system_b --method within_experiment --family F2_v2 --model xgboost --size 400000 --variant A00
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running system_b / within_experiment / F3_v2 / random_forest"
python -u .\src\37_feature_ablation.py --system system_b --method within_experiment --family F3_v2 --model random_forest --size 400000 --variant A00 A05 A17
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "Running system_b / within_experiment / F3_v2 / xgboost"
python -u .\src\37_feature_ablation.py --system system_b --method within_experiment --family F3_v2 --model xgboost --size 400000 --variant A00 A05 A17
if ($LASTEXITCODE -ne 0) { throw "400K confirmation failed" }

Write-Host "400K CONFIRMATION COMPLETED"