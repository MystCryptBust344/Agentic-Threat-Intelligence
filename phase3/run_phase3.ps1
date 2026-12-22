# run_phase3.ps1 - full Phase 3 run on Windows: tests, catalog, 4 feature modes x 5 seeds (in parallel), evaluation.
# Usage (from phase3/):  powershell -ExecutionPolicy Bypass -File run_phase3.ps1
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here
$py = Join-Path $here "..\.venv-win\Scripts\python.exe"
$logs = Join-Path $here "runs\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$t0 = Get-Date
"start $($t0.ToString('s'))" | Out-File "$logs\timing.txt" -Encoding utf8

& $py -m pytest tests -q -p no:cacheprovider -W ignore *> "$logs\pytest.log"
if ($LASTEXITCODE -ne 0) { throw "tests failed, see $logs\pytest.log" }
& $py -W ignore kg_adapter.py *> "$logs\catalog.log"
if ($LASTEXITCODE -ne 0) { throw "catalog build failed, see $logs\catalog.log" }

$modes = @("full", "no_embeddings", "no_kg", "oracle_actor")
$procs = foreach ($m in $modes) {
    Start-Process -FilePath $py -ArgumentList @("-W", "ignore", "train.py", "--features", $m, "--seeds", "0", "1", "2", "3", "4", "--run-name", $m, "--threads", "2") `
        -WorkingDirectory $here -RedirectStandardOutput "$logs\train_$m.log" -RedirectStandardError "$logs\train_$m.err" `
        -NoNewWindow -PassThru
}
$procs | Wait-Process
foreach ($i in 0..($modes.Count - 1)) {
    if ($procs[$i].ExitCode -ne 0) { throw "training $($modes[$i]) failed (exit $($procs[$i].ExitCode)), see $logs\train_$($modes[$i]).err" }
}
"training done $((Get-Date).ToString('s'))" | Out-File "$logs\timing.txt" -Append -Encoding utf8

& $py -W ignore evaluate.py --runs full no_embeddings no_kg oracle_actor --episodes 300 --traces 5 *> "$logs\evaluate.log"
if ($LASTEXITCODE -ne 0) { throw "evaluation failed, see $logs\evaluate.log" }
"evaluation done $((Get-Date).ToString('s'))" | Out-File "$logs\timing.txt" -Append -Encoding utf8
"total minutes: $([math]::Round(((Get-Date) - $t0).TotalMinutes, 1))" | Out-File "$logs\timing.txt" -Append -Encoding utf8
