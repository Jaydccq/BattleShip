# RL Autoresearch On This Windows Machine

This repository already contains an `autoresearch`-style loop for the RL stack, but the original shell scripts assume a Linux `AutoDL` box and paths like `/root/autodl-tmp/...`.

For this workstation, use the local PowerShell flow below instead.

## What This Machine Looks Like

- OS shell: PowerShell
- Workstation: `ASUSTeK COMPUTER INC. ROG Zephyrus M15 GU502LV_GU502LV`
- CPU: `Intel(R) Core(TM) i7-10875H CPU @ 2.30GHz` (`8` physical cores / `16` logical processors)
- RAM: `39.8 GiB`
- Default Python on PATH: `C:\Python314\python.exe` (`3.14.3`)
- Discrete GPU: `NVIDIA GeForce RTX 2060` with `6144 MiB` VRAM
- Integrated GPU: `Intel(R) UHD Graphics`
- NVIDIA driver / CUDA runtime: `572.70` / `12.8`
- `uv` and `conda` are not on `PATH`

## Why The New Local Scripts Exist

The existing `rl/run_autoresearch.sh` is tuned for a larger Linux machine:

- it assumes bash
- it writes to `/root/autodl-tmp`
- it defaults to `n_envs=64`
- it assumes an existing Phase 5 baseline checkpoint on disk

That is not a safe default for this machine. The local PowerShell wrapper keeps the same experiment loop, but switches to:

- local Windows paths
- the project virtual environment under `rl/.venv`
- `research/run_experiment.py` for automatic `results.tsv` logging
- conservative defaults for a 6 GB GPU
- `DummyVecEnv` by default, because Windows pipe-based subprocess envs are less robust in this local tooling setup

## One-Time Environment Setup

From the repository root:

```powershell
cd .\rl
.\setup_windows_env.ps1
```

This creates `rl/.venv`, installs PyTorch with CUDA 12.8 wheels, installs the RL Python stack, and verifies that CUDA is visible from PyTorch.

If you want to rebuild the environment:

```powershell
.\setup_windows_env.ps1 -ForceRecreate
```

## Smoke Test

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Then run:

```powershell
python -m pytest battleship_env/test_env.py agents/test_agents.py -q
```

## Running A Local Baseline Experiment

If you do not yet have a pretrained RL checkpoint on this machine, start from scratch:

```powershell
.\run_autoresearch.ps1 -Tag baseline-local
```

This writes outputs under `rl/research/`:

- `research/results.tsv`
- `research/runs/<experiment-id>/train.log`
- `research/runs/<experiment-id>/summary.json`
- `research/best_run.json`

## Fine-Tuning From An Existing Baseline

If you already have a `best_model` checkpoint, pass the path without changing Python code:

```powershell
.\run_autoresearch.ps1 `
  -Tag phase5a-local `
  -BaselineModel "D:\models\battleship_models_phase5a\best_model\best_model"
```

## Fine-Tuning Directly From Hugging Face Hub

Your repo already exposes helper usage like:

```python
from training.hub import load_model_from_hub

model = load_model_from_hub("Hanks1234/battleship-ppo-phase5a")
```

The local PowerShell runner now accepts the repo id directly, so you do not need a manual pre-download step:

```powershell
.\run_autoresearch.ps1 `
  -Tag phase5a-hub `
  -BaselineRepoId "Hanks1234/battleship-ppo-phase5a"
```

Or for the newer checkpoint:

```powershell
.\run_autoresearch.ps1 `
  -Tag phase5b-hub `
  -BaselineRepoId "Hanks1234/battleship-ppo-phase5b"
```

If the Hub repo stores a different filename, override it with `-BaselineFilename`.

The wrapper will also reuse `research/best_run.json` automatically when it exists.

## Parallel For-Loop Training On This Machine

If you want higher CPU and RAM utilization than a single local `DummyVecEnv` run can provide, use the parallel PowerShell launcher:

```powershell
.\run_autoresearch_parallel.ps1
```

This script uses a PowerShell `for` loop to launch multiple independent training workers from the same baseline. On this workstation the conservative default is:

- `c=2` workers
- current best local baseline from `research/best_run.json`
- one worker-local ledger and one worker-local runs directory per worker
- append the finished rows back into the main `research/mar18_phase5b_30min_results.tsv`

Why `c=2` here:

- the machine has `8` physical CPU cores, `16` logical CPU threads, and `39.8 GiB` RAM, so two Python trainers are safe
- the GPU is only `6 GB`, so `2` concurrent PPO jobs is a safer starting point than `3+`
- this raises CPU and memory usage without relying on Windows subprocess vector-env plumbing

Use this mode for search throughput, not for one best-score long run. If the goal is to push the lowest possible `eval/mean_shots` from the strongest current checkpoint, prefer a single worker so one PPO job owns the whole GPU.

## Current Best Local Configuration

The current best result on this machine is `109.6` mean shots. That run used:

- `reward_preset=efficiency_v2_infogain`
- `n_envs=4`
- `n_steps=128`
- `batch_size=128`
- `n_epochs=1`
- `lr=1e-5`
- `gamma=0.995`
- `clip_range=0.05`
- `ent_coef=0.002`
- `ent_coef_final=0.0002`
- `time_budget=1800s` for the comparable 30-minute series
- `eval_freq=10000`
- `n_eval_episodes=10`
- `use_subproc=false`

For this Windows workstation, this configuration has outperformed nearby changes such as lower `lr`, lower `clip_range`, larger rollout sizes, and several reward variants.

## Device Choice On This Machine

Do not read the current setup as "everything runs on GPU". The actual split is:

- environment stepping stays on CPU
- PPO forward/backward/update runs on CUDA when `-Device cuda` or `auto` selects it

Short local benchmarks favored CUDA over CPU for this project on this workstation, so the current recommendation for best-score training is:

- one worker
- `-Device cuda`
- `DummyVecEnv`

The training code now loads the pretrained checkpoint on CPU first and only keeps the live training model on CUDA. This reduces GPU memory pressure during initialization and is more stable for long local runs on Windows.

## Recommended 10M Long Run

For a long continuation run from the current local best, use one worker and let the timesteps budget stop the run instead of a wall-clock budget:

```powershell
cd C:\Users\18050\Desktop\BattleShip\rl
.\run_autoresearch.ps1 `
  -Tag mar19-10m-bestcfg-cuda `
  -Description "10M single-worker cuda from best 109.6 (checkpoint loads on cpu)" `
  -BaselineModel "C:\Users\18050\Desktop\BattleShip\rl\research\mar18_phase5b_30min_runs\20260318-201503-mar18-phase5b-30min-nepoch1-entfinal0002\model\best_model\best_model" `
  -ResultsTsv "mar18_phase5b_30min_results.tsv" `
  -RunsDir "mar19_10m_runs" `
  -TimeBudgetSeconds 0 `
  -TotalTimesteps 10000000 `
  -NEnvs 4 `
  -NSteps 128 `
  -BatchSize 128 `
  -NEpochs 1 `
  -Lr 1e-5 `
  -Gamma 0.995 `
  -ClipRange 0.05 `
  -EntCoef 0.002 `
  -EntCoefFinal 0.0002 `
  -RewardPreset efficiency_v2_infogain `
  -EnemyMoveProb 0.02 `
  -EnemyMoveMax 3 `
  -EvalFreq 50000 `
  -EvalEpisodes 10 `
  -Seed 42 `
  -Device cuda
```

Notes for this long run:

- keep `c=1`; do not share the RTX 2060 across two trainers if the goal is the best single result
- keep `UseSubproc` off on this Windows machine
- use a lower-eval-overhead setting (`50000 x 10`) than the 30-minute sweep
- reuse the main `mar18_phase5b_30min_results.tsv` ledger so `best_run.json` only updates if the 10M run really beats `109.6`
- expect roughly `11-13` hours on this workstation, depending on actual steady-state FPS and eval overhead

## Recommended Next Command

Once the environment is installed, a practical first validation run is:

```powershell
.\run_autoresearch.ps1 `
  -Tag smoke `
  -TimeBudgetSeconds 120 `
  -TotalTimesteps 200000 `
  -NEnvs 4 `
  -NSteps 128 `
  -BatchSize 128 `
  -EvalFreq 5000 `
  -EvalEpisodes 5
```

That is short enough to validate the pipeline without committing to a full research budget.
