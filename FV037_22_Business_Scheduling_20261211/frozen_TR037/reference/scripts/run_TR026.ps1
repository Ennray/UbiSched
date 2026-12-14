param(
    [ValidateSet("smoke", "pilot", "full")][string]$Mode = "pilot",
    [ValidateSet("cuda", "cpu")][string]$Device = "cuda",
    [int]$Workers = 1,
    [string]$TR023Output = "",
    [string]$ResumeOutput = ""
)
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot
$Python = Join-Path $repoRoot ".venv-gpu\Scripts\python.exe"
$entry = Join-Path $PSScriptRoot "run_TR026_critic_normalization.py"
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Verified GPU Python not found: $Python" }
if (-not (Test-Path -LiteralPath $entry -PathType Leaf)) { throw "Missing TR026 script: $entry" }
if ($Device -eq "cuda" -and $Workers -ne 1) { throw "CUDA requires -Workers 1" }
if ($Workers -lt 1) { throw "Workers must be positive" }
if ($ResumeOutput) {
    $runDir = (Resolve-Path -LiteralPath $ResumeOutput).Path
    $resumeConfigFile = Join-Path $runDir "experiment_config.json"
    if (-not (Test-Path -LiteralPath $resumeConfigFile -PathType Leaf)) { throw "Resume directory has no experiment_config.json" }
    $resumeConfig = Get-Content -LiteralPath $resumeConfigFile -Raw -Encoding UTF8 | ConvertFrom-Json
    $expectedDevice = if ($Device -eq "cuda") { "cuda:0" } else { "cpu" }
    if ($resumeConfig.protocol -ne "TR026-paired-critic-normalization-v1") { throw "ResumeOutput must be a TR026 result directory" }
    if ($resumeConfig.mode -ne $Mode -or $resumeConfig.device -ne $expectedDevice) { throw "Resume mode and device must match the original experiment" }
} else {
    $runName = "TR026_critic_$(Get-Date -Format 'yyyyMMdd_HHmmss')_$([Guid]::NewGuid().ToString('N').Substring(0,6))"
    $runDir = Join-Path (Join-Path $repoRoot "outputs") $runName
}
$cliArgs = @("-u", $entry, "--output-dir", $runDir, "--mode", $Mode, "--device", $Device, "--workers", "$Workers")
if ($TR023Output) { $cliArgs += @("--source-output", $TR023Output) }
if ($ResumeOutput) { $cliArgs += "--resume" }
$consoleFile = "$runDir.console.log"
New-Item -ItemType Directory -Force -Path (Join-Path $repoRoot "outputs") | Out-Null
$runExitCode = 1
$oldPreference = $ErrorActionPreference
try {
    $ErrorActionPreference = "Continue"
    & $Python @cliArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $consoleFile
    $runExitCode = $LASTEXITCODE
} finally { $ErrorActionPreference = $oldPreference }
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
$runExitCode | Set-Content -Encoding UTF8 (Join-Path $runDir "exit_code.txt")
if (Test-Path -LiteralPath $consoleFile) { Get-Content -LiteralPath $consoleFile | Add-Content -Encoding UTF8 (Join-Path $runDir "console.log"); Remove-Item -LiteralPath $consoleFile }
Compress-Archive -Path (Join-Path $runDir "*") -DestinationPath "$runDir.zip" -Force
Write-Host "Exit code: $runExitCode"
Write-Host "Result ZIP: $runDir.zip"
exit $runExitCode
