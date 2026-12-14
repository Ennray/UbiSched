param(
    [ValidateSet("smoke", "pilot", "full")][string]$Mode = "full",
    [ValidateSet("cuda", "cpu")][string]$Device = "cuda",
    [string]$TR023Output = ""
)
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot
$Python = Join-Path $repoRoot ".venv-gpu\Scripts\python.exe"
$entry = Join-Path $PSScriptRoot "run_TR025_learning_diagnostics.py"
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Verified GPU Python not found: $Python" }
if (-not (Test-Path -LiteralPath $entry -PathType Leaf)) { throw "Missing TR025 script: $entry" }
$runName = "TR025_diagnostics_$(Get-Date -Format 'yyyyMMdd_HHmmss')_$([Guid]::NewGuid().ToString('N').Substring(0,6))"
$runDir = Join-Path (Join-Path $repoRoot "outputs") $runName
$consoleFile = "$runDir.console.log"
New-Item -ItemType Directory -Force -Path (Join-Path $repoRoot "outputs") | Out-Null
$runExitCode = 1
$oldPreference = $ErrorActionPreference
$runArgs = @("-u", $entry, "--output-dir", $runDir, "--mode", $Mode, "--device", $Device)
if ($TR023Output -ne "") { $runArgs += @("--source-output", $TR023Output) }
try {
    $ErrorActionPreference = "Continue"
    & $Python @runArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $consoleFile
    $runExitCode = $LASTEXITCODE
} finally { $ErrorActionPreference = $oldPreference }
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
$runExitCode | Set-Content -Encoding UTF8 (Join-Path $runDir "exit_code.txt")
if (Test-Path -LiteralPath $consoleFile) { Move-Item -LiteralPath $consoleFile -Destination (Join-Path $runDir "console.log") }
Compress-Archive -Path (Join-Path $runDir "*") -DestinationPath "$runDir.zip" -Force
Write-Host "Exit code: $runExitCode"
Write-Host "Result ZIP: $runDir.zip"
exit $runExitCode
