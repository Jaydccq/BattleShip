param(
    [string]$PythonExe = "",
    [string]$Tag = "",
    [string]$Description = "",
    [string]$BaselineModel = "",
    [string]$BaselineRepoId = "",
    [string]$BaselineFilename = "final_model.zip",
    [string]$ResultsTsv = "results.tsv",
    [string]$RunsDir = "runs",
    [double]$TimeBudgetSeconds = 900,
    [int]$TotalTimesteps = 5000000,
    [int]$NEnvs = 8,
    [int]$NSteps = 256,
    [int]$BatchSize = 256,
    [int]$NEpochs = 2,
    [double]$Lr = 1e-5,
    [double]$Gamma = 0.995,
    [double]$ClipRange = 0.05,
    [double]$EntCoef = 0.002,
    [double]$EntCoefFinal = 0.0005,
    [string]$RewardPreset = "efficiency_v2_infogain",
    [double]$EnemyMoveProb = 0.02,
    [int]$EnemyMoveMax = 3,
    [int]$EvalFreq = 20000,
    [int]$EvalEpisodes = 20,
    [int]$Seed = 42,
    [string]$Device = "smart",
    [string]$BestRunPath = "best_run.json",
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

if (-not $PythonExe) {
    $venvPython = Join-Path $scriptDir ".venv\Scripts\python.exe"
    if (Test-Path $venvPython) {
        $PythonExe = $venvPython
    }
    else {
        $PythonExe = "python"
    }
}

if (-not $Tag) {
    $Tag = (Get-Date).ToString("yyyyMMdd-HHmm")
}

$ResultsTsv = Normalize-ResearchRelativePath $ResultsTsv
$RunsDir = Normalize-ResearchRelativePath $RunsDir
$BestRunPath = Normalize-ResearchRelativePath $BestRunPath

$resolveHubScript = Join-Path $scriptDir "research\resolve_hub_model.py"

if (-not $BaselineModel -and $BaselineRepoId) {
    Write-Host "Resolving baseline checkpoint from Hub: $BaselineRepoId/$BaselineFilename"
    $resolvedPath = (& $PythonExe $resolveHubScript --repo-id $BaselineRepoId --filename $BaselineFilename | Select-Object -Last 1).Trim()
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to resolve Hub baseline from $BaselineRepoId/$BaselineFilename"
    }
    if (-not $resolvedPath) {
        throw "Hub baseline resolution returned an empty path."
    }
    $BaselineModel = $resolvedPath
}

$bestRunFullPath = if ($BestRunPath) {
    Join-Path $scriptDir "research\$BestRunPath"
}
else {
    ""
}
if (-not $BaselineModel -and $bestRunFullPath -and (Test-Path $bestRunFullPath)) {
    try {
        $bestRun = Get-Content -Raw $bestRunFullPath | ConvertFrom-Json
        if ($bestRun.best_model_path) {
            $BaselineModel = [string]$bestRun.best_model_path
        }
    }
    catch {
        Write-Warning "Failed to parse research\\best_run.json, continuing without auto baseline."
    }
}

$trainArgs = @(
    "--total_timesteps", $TotalTimesteps,
    "--n_envs", $NEnvs,
    "--n_steps", $NSteps,
    "--batch_size", $BatchSize,
    "--n_epochs", $NEpochs,
    "--gamma", $Gamma,
    "--clip_range", $ClipRange,
    "--lr", $Lr,
    "--ent_coef", $EntCoef,
    "--ent_coef_final", $EntCoefFinal,
    "--reward_preset", $RewardPreset,
    "--eval_freq", $EvalFreq,
    "--n_eval_episodes", $EvalEpisodes,
    "--seed", $Seed,
    "--device", $Device,
    "--lr_schedule", "constant",
    "--enemy_move_prob", $EnemyMoveProb,
    "--enemy_move_max", $EnemyMoveMax
)

if ($UseRewardNorm) {
    $trainArgs += "--use_reward_norm"
}
if ($UseSubproc) {
    $trainArgs += "--use_subproc"
}
if ($ProgressBar) {
    $trainArgs += "--progress_bar"
}
if ($FireOnly) {
    $trainArgs += "--fire_only"
}
else {
    $trainArgs += "--no_fire_only"
}
if ($BaselineModel) {
    $trainArgs += @("--load_model", $BaselineModel)
}

if (-not $Description) {
    $baselineLabel = if ($BaselineModel) { "finetune" } else { "scratch" }
    $Description = "$baselineLabel lr=$Lr n_envs=$NEnvs n_steps=$NSteps batch=$BatchSize reward=$RewardPreset"
}

$command = @(
    "research/run_experiment.py",
    "--tag", $Tag,
    "--description", $Description,
    "--results_tsv", $ResultsTsv,
    "--runs_dir", $RunsDir,
    "--max_wall_time_seconds", $TimeBudgetSeconds,
    "--python", $PythonExe,
    "--best_run_path", $BestRunPath,
    "--"
) + $trainArgs

Write-Host "=== RL Autoresearch ==="
Write-Host "python       : $PythonExe"
Write-Host "tag          : $Tag"
Write-Host "baseline     : $(if ($BaselineModel) { $BaselineModel } else { '<scratch>' })"
if ($BaselineRepoId) {
    Write-Host "baseline_hub : $BaselineRepoId/$BaselineFilename"
}
Write-Host "time_budget  : $TimeBudgetSeconds s"
Write-Host "reward       : $RewardPreset"
Write-Host "n_envs       : $NEnvs"
Write-Host "n_steps      : $NSteps"
Write-Host "batch_size   : $BatchSize"
Write-Host "seed         : $Seed"
Write-Host "device       : $Device"
Write-Host "eval         : every $EvalFreq steps x $EvalEpisodes episodes"
Write-Host "results_tsv  : $ResultsTsv"
Write-Host "runs_dir     : $RunsDir"
Write-Host "best_run     : $(if ($BestRunPath) { $BestRunPath } else { '<disabled>' })"
Write-Host ""

& $PythonExe @command
