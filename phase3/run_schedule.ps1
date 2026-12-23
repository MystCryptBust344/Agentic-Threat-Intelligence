# run_schedule.ps1 - the pre-registered final run of results/README.md section 6e.
# Trains the schedule learner (dqfd, chosen by the pilot) for kg and no_kg, seeds 0-4, at most
# $Parallel processes at once, then evaluates once on the test seeds.
# Usage (from phase3/):  powershell -ExecutionPolicy Bypass -File .\run_schedule.ps1
param([int]$Parallel = 5)
$ErrorActionPreference = "Stop"
$py = (Resolve-Path ..\.venv-win\Scripts\python.exe).Path
New-Item -ItemType Directory -Force runs\logs | Out-Null
"start $(Get-Date -Format s)" | Out-File -Encoding utf8 runs\logs\schedule_timing.txt

$jobs = @()
foreach ($kg in @('--kg', '--no-kg')) {
    $run = if ($kg -eq '--kg') { 'sched_kg' } else { 'sched_nokg' }
    foreach ($s in 0..4) { $jobs += ,@($kg, $run, $s) }
}
$running = @()
foreach ($j in $jobs) {
    while (@($running | Where-Object { -not $_.HasExited }).Count -ge $Parallel) { Start-Sleep -Seconds 20 }
    $name = "$($j[1])_seed$($j[2])"
    $running += Start-Process -FilePath $py -NoNewWindow -PassThru `
        -ArgumentList @('-W', 'ignore', '-u', 'train_schedule.py', '--method', 'dqfd', $j[0], '--seed', "$($j[2])", '--run-name', $j[1]) `
        -RedirectStandardOutput "runs\logs\$name.log" -RedirectStandardError "runs\logs\$name.err"
}
$running | Wait-Process
"training done $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 runs\logs\schedule_timing.txt

& $py -W ignore evaluate_schedule.py --kg-run sched_kg --nokg-run sched_nokg --episodes 300 *> runs\logs\evaluate_schedule.log
"evaluation done $(Get-Date -Format s) (exit $LASTEXITCODE)" | Out-File -Append -Encoding utf8 runs\logs\schedule_timing.txt
Get-Content runs\logs\evaluate_schedule.log -Tail 30
