param(
    [ValidateSet('train','smoke','pilot')][string]$Mode='train',
    [ValidateSet('cuda','cpu')][string]$Device='cuda',
    [string]$ProjectRoot='E:\毕设\UbiSched',
    [string]$PythonPath='',
    [int]$Episodes=1024,
    [int]$TeacherEpisodes=128,
    [int]$ImitationEpochs=48,
    [int]$Seed=71,
    [ValidateSet('graph_transformer','transformer','mlp')][string]$Architecture='graph_transformer',
    [switch]$FromScratch
)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
if (-not $PythonPath) {$PythonPath=Join-Path $ProjectRoot '.venv-gpu\Scripts\python.exe'}
if (-not (Test-Path -LiteralPath $PythonPath)) {throw "Python was not found: $PythonPath"}
$PackageRoot=Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $PackageRoot
try {
    & $PythonPath -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) {throw 'Workflow checks failed; training was not started'}
    $RunName='FV037_'+$Mode+'_'+(Get-Date -Format 'yyyyMMdd_HHmmss')+'_'+[guid]::NewGuid().ToString('N').Substring(0,6)
    $OutputRoot=Join-Path $ProjectRoot 'outputs'
    New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null
    $OutputDir=Join-Path $OutputRoot $RunName
    $Arguments=@((Join-Path $PSScriptRoot 'civil_train.py'),'--mode',$Mode,'--device',$Device,'--episodes',"$Episodes",'--teacher-episodes',"$TeacherEpisodes",'--imitation-epochs',"$ImitationEpochs",'--seed',"$Seed",'--architecture',$Architecture,'--output',$OutputDir)
    if ($FromScratch) {$Arguments+='--from-scratch'}
    & $PythonPath @Arguments
    $RunExit=$LASTEXITCODE
    if (Test-Path -LiteralPath $OutputDir) {
        @{mode=$Mode;device=$Device;episodes=$Episodes;teacher_episodes=$TeacherEpisodes;imitation_epochs=$ImitationEpochs;seed=$Seed;architecture=$Architecture;exit_code=$RunExit;python=$PythonPath;project_root=$ProjectRoot} |
            ConvertTo-Json | Set-Content -LiteralPath (Join-Path $OutputDir 'invocation.json') -Encoding UTF8
        Compress-Archive -Path (Join-Path $OutputDir '*') -DestinationPath ($OutputDir+'.zip')
        Write-Host ('Result ZIP: '+$OutputDir+'.zip')
    }
    if ($RunExit -ne 0) {throw "Training failed, exit code $RunExit. Send the result ZIP and error_traceback.txt."}
} finally {Pop-Location}
