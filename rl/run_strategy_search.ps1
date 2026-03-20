param(
    [string]$PythonExe = "",
    [string]$ResultsTsv = "mar18_phase5b_30min_results.tsv",
    [string]$RunsDir = "strategy_search_runs",
    [double]$TimeBudgetSeconds = 1800,
    [int]$Passes = 0,
    [int]$BaseSeed = 420
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$researchDir = Join-Path $scriptDir "research"
Set-Location $scriptDir

if (-not $PythonExe) {
    $venvPython = Join-Path $scriptDir ".venv\Scripts\python.exe"
    if (Test-Path $venvPython) {
        $PythonExe = $venvPython
    }
    else {
        $PythonExe = "python"
    }
}

function Get-BestRun {
    $bestRunPath = Join-Path $researchDir "best_run.json"
    if (-not (Test-Path $bestRunPath)) {
        throw "Missing best_run.json at $bestRunPath"
    }
    return Get-Content -Raw -Path $bestRunPath | ConvertFrom-Json
}

function Invoke-StrategyRun {
    param(
        [hashtable]$Candidate,
        [int]$PassNumber,
        [int]$SeedValue
    )

    $bestRun = Get-BestRun
    $baselineModel = [string]$bestRun.best_model_path
    $baselineMetric = [double]$bestRun.best_eval_mean_shots
    $tag = "{0}-p{1:00}-s{2}" -f $Candidate.Name, $PassNumber, $SeedValue
    $description = (
        "strategy search pass {0} {1} seed={2} from best {3:N1}" -f
        $PassNumber, $Candidate.Name, $SeedValue, $baselineMetric
    )

    $command = @(
        "research/run_experiment.py",
        "--tag", $tag,
        "--description", $description,
        "--results_tsv", $ResultsTsv,
        "--runs_dir", $RunsDir,
        "--max_wall_time_seconds", $TimeBudgetSeconds,
        "--python", $PythonExe,
        "--best_run_path", "best_run.json",
        "--"
    ) + $Candidate.Args + @("--seed", $SeedValue, "--load_model", $baselineModel)

    Write-Host ""
    Write-Host ("--- pass {0} | {1} | seed={2} | baseline={3:N1} ---" -f
        $PassNumber, $Candidate.Name, $SeedValue, $baselineMetric)
    & $PythonExe @command
    $exitCode = $LASTEXITCODE

    if ($exitCode -ne 0) {
        Write-Warning ("Candidate {0} failed with exit code {1}" -f $Candidate.Name, $exitCode)
    }

    $updatedBest = Get-BestRun
    Write-Host ("current best: {0:N1} | {1}" -f
        [double]$updatedBest.best_eval_mean_shots, [string]$updatedBest.experiment)
}

$candidates = @(
    @{
        Name = "samecfg-eval5k"
        SeedOffset = 0
        Args = @(
            "--total_timesteps", "5000000",
            "--n_envs", "4",
            "--n_steps", "128",
            "--batch_size", "128",
            "--n_epochs", "1",
            "--gamma", "0.995",
            "--clip_range", "0.05",
            "--lr", "1e-5",
            "--ent_coef", "0.002",
            "--ent_coef_final", "0.0002",
            "--reward_preset", "efficiency_v2_infogain",
            "--eval_freq", "5000",
            "--n_eval_episodes", "10",
            "--device", "cuda",
            "--lr_schedule", "constant",
            "--enemy_move_prob", "0.02",
            "--enemy_move_max", "3",
            "--use_reward_norm",
            "--no_fire_only"
        )
    },
    @{
        Name = "linear-eval5k"
        SeedOffset = 1
        Args = @(
            "--total_timesteps", "5000000",
            "--n_envs", "4",
            "--n_steps", "128",
            "--batch_size", "128",
            "--n_epochs", "1",
            "--gamma", "0.995",
            "--clip_range", "0.05",
            "--lr", "1e-5",
            "--ent_coef", "0.002",
            "--ent_coef_final", "0.0002",
            "--reward_preset", "efficiency_v2_infogain",
            "--eval_freq", "5000",
            "--n_eval_episodes", "10",
            "--device", "cuda",
            "--lr_schedule", "linear",
            "--enemy_move_prob", "0.02",
            "--enemy_move_max", "3",
            "--use_reward_norm",
            "--no_fire_only"
        )
    },
    @{
        Name = "linear-lr5e6"
        SeedOffset = 2
        Args = @(
            "--total_timesteps", "5000000",
            "--n_envs", "4",
            "--n_steps", "128",
            "--batch_size", "128",
            "--n_epochs", "1",
            "--gamma", "0.995",
            "--clip_range", "0.05",
            "--lr", "5e-6",
            "--ent_coef", "0.002",
            "--ent_coef_final", "0.0002",
            "--reward_preset", "efficiency_v2_infogain",
            "--eval_freq", "5000",
            "--n_eval_episodes", "10",
            "--device", "cuda",
            "--lr_schedule", "linear",
            "--enemy_move_prob", "0.02",
            "--enemy_move_max", "3",
            "--use_reward_norm",
            "--no_fire_only"
        )
    },
    @{
        Name = "linear-lr5e6-ent001"
        SeedOffset = 3
        Args = @(
            "--total_timesteps", "5000000",
            "--n_envs", "4",
            "--n_steps", "128",
            "--batch_size", "128",
            "--n_epochs", "1",
            "--gamma", "0.995",
            "--clip_range", "0.05",
            "--lr", "5e-6",
            "--ent_coef", "0.001",
            "--ent_coef_final", "0.0002",
            "--reward_preset", "efficiency_v2_infogain",
            "--eval_freq", "5000",
            "--n_eval_episodes", "10",
            "--device", "cuda",
            "--lr_schedule", "linear",
            "--enemy_move_prob", "0.02",
            "--enemy_move_max", "3",
            "--use_reward_norm",
            "--no_fire_only"
        )
    },
    @{
        Name = "linear-lr5e6-n64b64"
        SeedOffset = 4
        Args = @(
            "--total_timesteps", "5000000",
            "--n_envs", "4",
            "--n_steps", "64",
            "--batch_size", "64",
            "--n_epochs", "1",
            "--gamma", "0.995",
            "--clip_range", "0.05",
            "--lr", "5e-6",
            "--ent_coef", "0.002",
            "--ent_coef_final", "0.0002",
            "--reward_preset", "efficiency_v2_infogain",
            "--eval_freq", "5000",
            "--n_eval_episodes", "10",
            "--device", "cuda",
            "--lr_schedule", "linear",
            "--enemy_move_prob", "0.02",
            "--enemy_move_max", "3",
            "--use_reward_norm",
            "--no_fire_only"
        )
    }
)

$passNumber = 0
while ($Passes -le 0 -or $passNumber -lt $Passes) {
    $passNumber += 1
    $bestRun = Get-BestRun
    Write-Host ""
    Write-Host ("=== strategy pass {0} | current best {1:N1} | {2} ===" -f
        $passNumber, [double]$bestRun.best_eval_mean_shots, [string]$bestRun.experiment)

    foreach ($candidate in $candidates) {
        $seedValue = $BaseSeed + (($passNumber - 1) * 100) + [int]$candidate.SeedOffset
        Invoke-StrategyRun -Candidate $candidate -PassNumber $passNumber -SeedValue $seedValue
    }
}
