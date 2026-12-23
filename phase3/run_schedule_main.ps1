# run_schedule_main.ps1 - the pre-registered run of results/README.md section 6f:
# learned schedule (dqfd from harden_4u1s) in the MAIN environment, kg and no_kg, seeds 0-4,
# then ONE evaluation on the fresh test seeds 3*10**12 + i.
# Usage (from phase3/):  powershell -ExecutionPolicy Bypass -File .\run_schedule_main.ps1
param([int]$Parallel = 5)
$ErrorActionPreference = "Stop"
$py = (Resolve-Path ..\.venv-win\Scripts\python.exe).Path
New-Item -ItemType Directory -Force runs\logs | Out-Null
"start $(Get-Date -Format s)" | Out-File -Encoding utf8 runs\logs\schedule_main_timing.txt

$jobs = @()
foreach ($kg in @('--kg', '--no-kg')) {
    $run = if ($kg -eq '--kg') { 'main_kg' } else { 'main_nokg' }
    foreach ($s in 0..4) { $jobs += ,@($kg, $run, $s) }
}
$running = @()
foreach ($j in $jobs) {
    while (@($running | Where-Object { -not $_.HasExited }).Count -ge $Parallel) { Start-Sleep -Seconds 20 }
    $name = "$($j[1])_seed$($j[2])"
    $running += Start-Process -FilePath $py -NoNewWindow -PassThru `
        -ArgumentList @('-W', 'ignore', '-u', 'train_schedule.py', '--method', 'dqfd', $j[0], '--seed', "$($j[2])",
                        '--run-name', $j[1], '--setting', 'current', '--teacher', 'harden_4u1s') `
        -RedirectStandardOutput "runs\logs\$name.log" -RedirectStandardError "runs\logs\$name.err"
}
$running | Wait-Process
"training done $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 runs\logs\schedule_main_timing.txt

& $py -W ignore evaluate_schedule.py --kg-run main_kg --nokg-run main_nokg --setting current `
    --best-rule harden_4u1s --seed-base 3000000000000 --flat-run full --tag _main --episodes 300 *> runs\logs\evaluate_schedule_main.log
"evaluation done $(Get-Date -Format s) (exit $LASTEXITCODE)" | Out-File -Append -Encoding utf8 runs\logs\schedule_main_timing.txt
Get-Content runs\logs\evaluate_schedule_main.log -Tail 30
