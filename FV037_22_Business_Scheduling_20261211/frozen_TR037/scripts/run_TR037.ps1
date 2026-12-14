param(
    [ValidateSet("smoke", "pilot", "full")][string]$Mode = "full",
    [ValidateSet("cuda", "cpu")][string]$Device = "cuda",
    [ValidateRange(1,8)][int]$Workers = 2,
    [string]$ProjectRoot = "E:\毕设\UbiSched",
    [string]$PythonPath = "",
    [string]$CheckpointRoot = "",
    [string]$ResumeOutput = ""
)
$ErrorActionPreference = "Stop"
$packageRoot = Split-Path -Parent $PSScriptRoot
$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
if (-not $PythonPath) { $PythonPath = Join-Path $ProjectRoot ".venv-gpu\Scripts\python.exe" }
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) { throw "Python not found: $PythonPath" }
if (-not $CheckpointRoot) { $CheckpointRoot = Join-Path $packageRoot "frozen" }
$CheckpointRoot = (Resolve-Path -LiteralPath $CheckpointRoot).Path
if ($ResumeOutput) { $runRoot = (Resolve-Path -LiteralPath $ResumeOutput).Path } else {
    $name = "TR037_formal_$(Get-Date -Format 'yyyyMMdd_HHmmss')_$([Guid]::NewGuid().ToString('N').Substring(0,6))"
    $runRoot = Join-Path (Join-Path $ProjectRoot "outputs") $name
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null
Write-Host "TR037 mode: $Mode; device: $Device; metrics workers: $Workers"
Write-Host "Results: $runRoot"
Write-Host "No training. Full mode: 116000 metric evaluations plus 3280 serial timing evaluations."
Write-Host "Twelve original checkpoints are bundled. Final TR036 scheduling source stays frozen."
function Invoke-CheckedPython([string[]]$Arguments) {
    $prior = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $PythonPath @Arguments 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $runRoot "console.log") -Append
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $prior }
    if ($code -ne 0) { throw "Python exited with code $code" }
}
$runExitCode = 1
try {
    $probe = "import sys,torch; print('Python:',sys.executable); print('PyTorch:',torch.__version__); print('CUDA available:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); sys.exit(0 if sys.argv[1]=='cpu' or torch.cuda.is_available() else 2)"
    Invoke-CheckedPython -Arguments @("-c", $probe, $Device)
    foreach ($phase in @("metrics", "timing")) {
        if ($phase -eq "metrics") { Write-Host "Checking frozen models and adapters, then running task evaluations. The initial preflight can take a few minutes." }
        if ($phase -eq "timing") { Write-Host "Starting serial cold-cache timing. Complete initial reference schedules are included in each method's cost." }
        $cli = @("-u", (Join-Path $PSScriptRoot "run_TR037.py"), "--mode", $Mode, "--phase", $phase, "--device", $Device, "--workers", "$Workers", "--output", (Join-Path $runRoot $phase), "--checkpoint-root", $CheckpointRoot)
        Invoke-CheckedPython -Arguments $cli
    }
    Invoke-CheckedPython -Arguments @("-u", (Join-Path $PSScriptRoot "analyze_TR037.py"), "--root", $runRoot)
    $runExitCode = 0
} catch {
    Write-Host $_
} finally {
    $runExitCode | Set-Content -Encoding UTF8 (Join-Path $runRoot "exit_code.txt")
    Compress-Archive -Path (Join-Path $runRoot "*") -DestinationPath "$runRoot.zip" -Force
    Write-Host "Exit code: $runExitCode"
    Write-Host "Result ZIP: $runRoot.zip"
}
exit $runExitCode
