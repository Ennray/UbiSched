param(
    [ValidateSet("compare", "cpu")]
    [string]$Device = "compare",
    [string]$Python = ""
)
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot
if ([string]::IsNullOrWhiteSpace($Python)) { $Python = Join-Path $repoRoot ".venv-gpu\Scripts\python.exe" }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "GPU environment Python not found: $Python" }
foreach ($name in @("run_device_benchmark.py", "ubisched_device_bridge.py", "run_TR023_expanded_training.py", "tr023_package_sha256.json")) {
    if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot $name) -PathType Leaf)) { throw "Required benchmark/TR023 file missing: $name" }
}
$runName = "Device_benchmark_$(Get-Date -Format 'yyyyMMdd_HHmmss')_$([Guid]::NewGuid().ToString('N').Substring(0,6))"
$runDir = Join-Path (Join-Path $repoRoot "outputs") $runName
$consoleFile = "$runDir.console.log"
New-Item -ItemType Directory -Force -Path (Join-Path $repoRoot "outputs") | Out-Null
$runExitCode = 1
$oldPreference = $ErrorActionPreference
try {
    $ErrorActionPreference = "Continue"
    & $Python -u (Join-Path $PSScriptRoot "run_device_benchmark.py") --output-dir $runDir --device $Device 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $consoleFile
    $runExitCode = $LASTEXITCODE
} finally { $ErrorActionPreference = $oldPreference }
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
$runExitCode | Set-Content -Encoding UTF8 (Join-Path $runDir "exit_code.txt")
if (Test-Path -LiteralPath $consoleFile) { Move-Item -LiteralPath $consoleFile -Destination (Join-Path $runDir "console.log") }
Compress-Archive -Path (Join-Path $runDir "*") -DestinationPath "$runDir.zip" -Force
Write-Host "Exit code: $runExitCode"
Write-Host "Result ZIP: $runDir.zip"
exit $runExitCode
