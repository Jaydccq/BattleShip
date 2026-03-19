param(
    [string]$PythonExe = "",
    [string]$BatchTag = "",
    [string]$BaselineModel = "",
    [string]$AggregateResultsTsv = "mar18_phase5b_30min_results.tsv",
    [int]$C = 2,
    [double]$TimeBudgetSeconds = 1800,
    [int]$TotalTimesteps = 5000000,
    [int]$NEnvs = 4,
    [int]$NSteps = 128,
    [int]$BatchSize = 128,
    [int]$NEpochs = 1,
    [double]$Lr = 1e-5,
    [double]$Gamma = 0.995,
    [double]$ClipRange = 0.05,
    [double]$EntCoef = 0.002,
    [double]$EntCoefFinal = 0.0002,
    [string]$RewardPreset = "efficiency_v2_infogain",
    [double]$EnemyMoveProb = 0.02,
    [int]$EnemyMoveMax = 3,
    [int]$EvalFreq = 10000,
    [int]$EvalEpisodes = 10,
    [int]$BaseSeed = 42,
    [string]$Device = "smart",
    [bool]$UseSubproc = $false,
    [bool]$FireOnly = $false,
    [bool]$UseRewardNorm = $true,
    [bool]$ProgressBar = $false
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

function Normalize-ResearchRelativePath {
    param([string]$PathValue)

    if (-not $PathValue) {
        return $PathValue
    }
    if ([System.IO.Path]::IsPathRooted($PathValue)) {
        return $PathValue
    }
    return ($PathValue -replace '^(research[\\/])+', '')
}

function Ensure-TsvHeader {
    param([string]$PathValue)

    $dir = Split-Path -Parent $PathValue
    if ($dir) {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
    }
    if (-not (Test-Path $PathValue)) {
        Set-Content -Path $PathValue -Value "timestamp`texperiment`tbest_eval_mean_shots`tlast_eval_mean_shots`telapsed_seconds`tstatus`tdescription`tcommand"
    }
}

function Read-BestMetric {
    param([string]$PathValue)

    if (-not (Test-Path $PathValue)) {
        return $null
    }
    $rows = Import-Csv -Path $PathValue -Delimiter "`t"
    $best = $null
    foreach ($row in $rows) {
        if ($row.status -eq "crash") {
            continue
        }
        $raw = [string]$row.best_eval_mean_shots
        if (-not $raw) {
            continue
        }
        $metric = 0.0
        if ([double]::TryParse($raw, [ref]$metric)) {
            if ($null -eq $best -or $metric -lt $best) {
                $best = $metric
            }
        }
    }
    return $best
}

function Append-RowToTsv {
    param(
        [string]$PathValue,
        [hashtable]$Row
    )

    $cols = @(
        "timestamp",
        "experiment",
        "best_eval_mean_shots",
        "last_eval_mean_shots",
        "elapsed_seconds",
        "status",
        "description",
        "command"
    )
    $values = foreach ($col in $cols) {
        ([string]$Row[$col]).Replace("`t", "    ").Replace("`r", " ").Replace("`n", " ")
    }
    Add-Content -Path $PathValue -Value ($values -join "`t")
}

function Read-JsonFile {
    param([string]$PathValue)
    if (-not (Test-Path $PathValue)) {
        return $null
    }
    return Get-Content -Raw -Path $PathValue | ConvertFrom-Json
}

if (-not $PythonExe) {
    $venvPython = Join-Path $scriptDir ".venv\Scripts\python.exe"
    if (Test-Path $venvPython) {
        $PythonExe = $venvPython
    }
    else {
        $PythonExe = "python"
    }
}

if (-not $BatchTag) {
    $BatchTag = "{0}-c{1}" -f (Get-Date).ToString("yyyyMMdd-HHmmss"), $C
}

$AggregateResultsTsv = Normalize-ResearchRelativePath $AggregateResultsTsv
$aggregateResultsFullPath = Join-Path $scriptDir "research\$AggregateResultsTsv"
Ensure-TsvHeader $aggregateResultsFullPath

$globalBestRunPath = Join-Path $scriptDir "research\best_run.json"
$globalBestBefore = Read-JsonFile $globalBestRunPath
$previousBestMetric = Read-BestMetric $aggregateResultsFullPath
$promotionBaselineMetric = if ($globalBestBefore -and $null -ne $globalBestBefore.best_eval_mean_shots) {
    [double]$globalBestBefore.best_eval_mean_shots
}
else {
    $previousBestMetric
}

if (-not $BaselineModel -and $globalBestBefore -and $globalBestBefore.best_model_path) {
    $BaselineModel = [string]$globalBestBefore.best_model_path
}

if (-not $BaselineModel) {
    throw "No baseline model resolved. Pass -BaselineModel or create research\\best_run.json first."
}

$batchRoot = Join-Path $scriptDir "research\parallel_batches\$BatchTag"
New-Item -ItemType Directory -Force -Path $batchRoot | Out-Null

$runScript = Join-Path $scriptDir "run_autoresearch.ps1"
$workers = @()

Write-Host "=== RL Autoresearch Parallel Batch ==="
Write-Host "batch_tag    : $BatchTag"
Write-Host "baseline     : $BaselineModel"
Write-Host "workers (c)  : $C"
Write-Host "n_envs each  : $NEnvs"
Write-Host "n_epochs     : $NEpochs"
Write-Host "reward       : $RewardPreset"
Write-Host "device       : $Device"
Write-Host "master_tsv   : $AggregateResultsTsv"
Write-Host ""

for ($i = 0; $i -lt $C; $i++) {
    $workerIndex = $i + 1
    $workerName = "w{0:D2}" -f $workerIndex
    $workerTag = "$BatchTag-$workerName"
    $workerSeed = $BaseSeed + $i
    $workerResults = "parallel_batches\$BatchTag\${workerName}_results.tsv"
    $workerRuns = "parallel_batches\$BatchTag\${workerName}_runs"
    $workerBestRun = "parallel_batches\$BatchTag\${workerName}_best_run.json"
    $workerStdout = Join-Path $batchRoot "${workerName}.launcher.out.log"
    $workerStderr = Join-Path $batchRoot "${workerName}.launcher.err.log"
    $description = "parallel batch $BatchTag $workerName seed=$workerSeed from shared baseline"

    $workerParams = @{
        PythonExe = $PythonExe
        Tag = $workerTag
        Description = $description
        BaselineModel = $BaselineModel
        ResultsTsv = $workerResults
        RunsDir = $workerRuns
        BestRunPath = $workerBestRun
        TimeBudgetSeconds = $TimeBudgetSeconds
        TotalTimesteps = $TotalTimesteps
        NEnvs = $NEnvs
        NSteps = $NSteps
        BatchSize = $BatchSize
        NEpochs = $NEpochs
        Lr = $Lr
        Gamma = $Gamma
        ClipRange = $ClipRange
        EntCoef = $EntCoef
        EntCoefFinal = $EntCoefFinal
        RewardPreset = $RewardPreset
        EnemyMoveProb = $EnemyMoveProb
        EnemyMoveMax = $EnemyMoveMax
        EvalFreq = $EvalFreq
        EvalEpisodes = $EvalEpisodes
        Seed = $workerSeed
        Device = $Device
        UseSubproc = $UseSubproc
        FireOnly = $FireOnly
        UseRewardNorm = $UseRewardNorm
        ProgressBar = $ProgressBar
    }

    $job = Start-Job -Name $workerTag -ArgumentList $scriptDir, $runScript, $workerParams, $workerStdout -ScriptBlock {
        param($workingDir, $scriptPath, $workerParams, $launcherLog)
        Set-Location $workingDir
        & $scriptPath @workerParams *> $launcherLog
        [pscustomobject]@{
            exit_code = $LASTEXITCODE
        }
    }

    $workers += [pscustomobject]@{
        Name = $workerName
        Tag = $workerTag
        Seed = $workerSeed
        ResultsPath = Join-Path $scriptDir "research\$workerResults"
        BestRunPath = Join-Path $scriptDir "research\$workerBestRun"
        StdoutPath = $workerStdout
        StderrPath = $workerStderr
        Job = $job
    }

    Write-Host ("launched     : {0} seed={1} job={2}" -f $workerName, $workerSeed, $job.Id)
}

$null = Wait-Job -Job ($workers.Job)

$completed = @()
foreach ($worker in $workers) {
    $jobOutput = Receive-Job -Job $worker.Job -Keep -ErrorAction SilentlyContinue
    $exitCode = if ($worker.Job.State -eq "Completed" -and $jobOutput) {
        [int]$jobOutput[-1].exit_code
    }
    else {
        1
    }
    $row = $null
    if (Test-Path $worker.ResultsPath) {
        $row = Import-Csv -Path $worker.ResultsPath -Delimiter "`t" | Select-Object -Last 1
    }
    $bestRun = Read-JsonFile $worker.BestRunPath
    $metric = $null
    if ($row -and $row.best_eval_mean_shots) {
        $metricValue = 0.0
        if ([double]::TryParse([string]$row.best_eval_mean_shots, [ref]$metricValue)) {
            $metric = $metricValue
        }
    }
    $completed += [pscustomobject]@{
        Name = $worker.Name
        Tag = $worker.Tag
        Seed = $worker.Seed
        ExitCode = $exitCode
        Row = $row
        Metric = $metric
        BestRun = $bestRun
        StdoutPath = $worker.StdoutPath
        StderrPath = $worker.StderrPath
    }
}

$successful = $completed | Where-Object { $_.ExitCode -eq 0 -and $null -ne $_.Metric }
$winner = $null
if ($successful) {
    $winner = $successful | Sort-Object Metric, Seed | Select-Object -First 1
}

foreach ($item in $completed) {
    if (-not $item.Row) {
        Append-RowToTsv -PathValue $aggregateResultsFullPath -Row @{
            timestamp = (Get-Date).ToString("yyyyMMdd-HHmmss")
            experiment = $item.Tag
            best_eval_mean_shots = ""
            last_eval_mean_shots = ""
            elapsed_seconds = ""
            status = "crash"
            description = "parallel batch $BatchTag $($item.Name) launcher failed"
            command = "launcher stdout=$($item.StdoutPath) stderr=$($item.StderrPath)"
        }
        continue
    }

    $status = "discard"
    if ($winner -and $item.Tag -eq $winner.Tag) {
        if ($null -eq $promotionBaselineMetric -or $winner.Metric -lt $promotionBaselineMetric) {
            $status = "keep"
        }
    }

    Append-RowToTsv -PathValue $aggregateResultsFullPath -Row @{
        timestamp = $item.Row.timestamp
        experiment = $item.Row.experiment
        best_eval_mean_shots = $item.Row.best_eval_mean_shots
        last_eval_mean_shots = $item.Row.last_eval_mean_shots
        elapsed_seconds = $item.Row.elapsed_seconds
        status = $status
        description = $item.Row.description
        command = $item.Row.command
    }
}

if ($winner -and $winner.BestRun -and ($null -eq $promotionBaselineMetric -or $winner.Metric -lt $promotionBaselineMetric)) {
    $winner.BestRun | ConvertTo-Json -Depth 5 | Set-Content -Path $globalBestRunPath
}

$batchSummary = [pscustomobject]@{
    batch_tag = $BatchTag
    workers = $C
    baseline_model = $BaselineModel
    previous_best_eval_mean_shots = $promotionBaselineMetric
    winner_experiment = if ($winner) { $winner.Tag } else { "" }
    winner_best_eval_mean_shots = if ($winner) { $winner.Metric } else { $null }
    aggregate_results_tsv = $aggregateResultsFullPath
}
$batchSummary | ConvertTo-Json -Depth 5 | Set-Content -Path (Join-Path $batchRoot "batch_summary.json")

Write-Host ""
Write-Host "=== Batch Summary ==="
foreach ($item in $completed | Sort-Object Metric, Seed) {
    $metricText = if ($null -ne $item.Metric) { "{0:N4}" -f $item.Metric } else { "<crash>" }
    Write-Host ("{0} seed={1} exit={2} metric={3}" -f $item.Name, $item.Seed, $item.ExitCode, $metricText)
}
Write-Host "aggregate_tsv : $aggregateResultsFullPath"
if ($winner) {
    Write-Host ("winner        : {0} ({1:N4})" -f $winner.Tag, $winner.Metric)
}
