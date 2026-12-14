param(
    [ValidateSet("smoke", "discovery", "confirmation", "full")][string]$Mode = "full",
    [ValidateSet("cuda", "cpu")][string]$Device = "cuda",
    [string]$ProjectRoot = "E:\毕设\UbiSched",
    [string]$TR032Output = "",
    [string]$TR033Output = "",
    [string]$ResumeOutput = "",
    [string]$PythonPath = "",
    [ValidateRange(1,8)][int]$Workers = 1,
    [switch]$NoCache
)
$ErrorActionPreference = "Stop"
$packageRoot = Split-Path -Parent $PSScriptRoot
$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
if (-not $PythonPath) { $PythonPath = Join-Path $ProjectRoot ".venv-gpu\Scripts\python.exe" }
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) { throw "Python not found: $PythonPath" }
if (-not $TR032Output) { $TR032Output = Join-Path $packageRoot "frozen\TR032" }
if (-not $TR033Output) { $TR033Output = Join-Path $packageRoot "frozen\TR033" }
$TR032Output = (Resolve-Path -LiteralPath $TR032Output).Path
$TR033Output = (Resolve-Path -LiteralPath $TR033Output).Path
if ($ResumeOutput) { $runRoot = (Resolve-Path -LiteralPath $ResumeOutput).Path } else {
    $runName = "TR036_development_$(Get-Date -Format 'yyyyMMdd_HHmmss')_$([Guid]::NewGuid().ToString('N').Substring(0,6))"
    $runRoot = Join-Path (Join-Path $ProjectRoot "outputs") $runName
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null
Write-Host "TR036 mode: $Mode; device: $Device"
Write-Host "Results: $runRoot"
Write-Host "Complete-plan retention. Six frozen models. No training. Full mode: 6032 episodes."
function Invoke-CheckedPython([string[]]$Arguments) {
    $prior = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $PythonPath @Arguments 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $runRoot "console.log") -Append
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $prior }
    if ($code -ne 0) { throw "Python exited with code $code" }
}
$modes = if ($Mode -eq "full") { @("discovery", "confirmation") } else { @($Mode) }
$runExitCode = 1
try {
    foreach ($part in $modes) {
        if ($part -eq "confirmation" -and -not (Test-Path -LiteralPath (Join-Path $runRoot "frozen_selection.json"))) { throw "Confirmation requires frozen discovery results. Run full or resume the discovery run root." }
        $cli = @("-u", (Join-Path $PSScriptRoot "run_TR036.py"), "--mode", $part, "--device", $Device, "--output", (Join-Path $runRoot $part), "--tr032-output", $TR032Output, "--tr033-output", $TR033Output, "--workers", "$Workers")
        if (-not $NoCache) { $cli += "--cache" }
        Invoke-CheckedPython -Arguments $cli
        if ($part -ne "smoke") {
            $analysis = @("-u", (Join-Path $PSScriptRoot "analyze_TR036.py"), "--root", $runRoot)
            if ($part -eq "discovery") { $analysis += "--freeze-only" }
            Invoke-CheckedPython -Arguments $analysis
        }
    }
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
