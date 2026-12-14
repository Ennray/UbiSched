param(
    [ValidateSet("smoke", "pilot", "full")]
    [string]$Mode = "full",
    [ValidateRange(1, 3)]
    [int]$Workers = 3,
    [string]$ResumeOutput = "",
    [string]$Python = ""
)
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot
if ([string]::IsNullOrWhiteSpace($Python)) { $Python = Join-Path $repoRoot ".venv\Scripts\python.exe" }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Python interpreter not found: $Python" }
$Python = (Resolve-Path -LiteralPath $Python).Path
$requiredFiles = @("run_TR023_expanded_training.py", "tr023_checks.py", "tr023_fast_env.py", "tr023_models.py", "tr023_ppo_update.py", "tr023_reference_source_sha256.json", "tr023_scenarios.py", "tr023_support.py", "tr023_trace_audit.py", "tr023_verify.py", "tr023_package_sha256.json")
foreach ($name in $requiredFiles) {
    $required = Join-Path $PSScriptRoot $name
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) { throw "Required TR023 file missing: $required" }
}
New-Item -ItemType Directory -Force -Path (Join-Path $repoRoot "outputs") | Out-Null
if ([string]::IsNullOrWhiteSpace($ResumeOutput)) {
    $runName = "TR023_expanded_training_$(Get-Date -Format 'yyyyMMdd_HHmmss')_$([Guid]::NewGuid().ToString('N').Substring(0,6))"
    $runDir = Join-Path (Join-Path $repoRoot "outputs") $runName
} else {
    if (-not (Test-Path -LiteralPath $ResumeOutput -PathType Container)) { throw "Resume folder not found: $ResumeOutput" }
    $runDir = (Resolve-Path -LiteralPath $ResumeOutput).Path
}
$cliArgs = @("-u", (Join-Path $PSScriptRoot "run_TR023_expanded_training.py"), "--output-dir", $runDir, "--mode", $Mode, "--workers", "$Workers")
if (-not [string]::IsNullOrWhiteSpace($ResumeOutput)) { $cliArgs += "--resume" }
$attempt = Get-Date -Format 'yyyyMMdd_HHmmss'
$consoleFile = "$runDir.$attempt.console.log"
Write-Host "TR023 mode: $Mode, CPU workers: $Workers"
Write-Host "Results: $runDir"
Write-Host "No UE or AirSim is needed. Do not deploy these research weights."
$trainExitCode = 1
$previousPreference = $ErrorActionPreference
try {
    $ErrorActionPreference = "Continue"
    & $Python @cliArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $consoleFile
    $trainExitCode = $LASTEXITCODE
} finally { $ErrorActionPreference = $previousPreference }
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
$cliArgs | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $runDir "command_args_$attempt.json")
$trainExitCode | Set-Content -Encoding UTF8 (Join-Path $runDir "exit_code.txt")
if (Test-Path -LiteralPath $consoleFile) { Move-Item -LiteralPath $consoleFile -Destination (Join-Path $runDir "console_$attempt.log") }
Compress-Archive -Path (Join-Path $runDir "*") -DestinationPath "$runDir.zip" -Force
Write-Host "Exit code: $trainExitCode"
Write-Host "Result ZIP: $runDir.zip"
exit $trainExitCode
