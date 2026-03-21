# RL Autoresearch On This Windows/WSL2 Machine

This repo previously had a local workflow documented for a Windows-native PowerShell box with an RTX 2060. That is no longer the active machine.

The current workstation is a Windows host running the RL stack inside WSL2, so the safest local path is now the checked-in bash launcher plus the project virtualenv under `rl/.venv`.

## What This Machine Looks Like

- Host/runtime used for local training: `WSL2` (`Linux 6.6.87.2-microsoft-standard-WSL2`)
- Shell used for the validated local flow: `bash`
- CPU: `AMD Ryzen 7 9700X 8-Core Processor`
- Logical CPUs visible inside WSL: `16`
- RAM visible inside WSL: about `15 GiB`
- System Python on PATH: `python3` -> `3.10.12`
- Project virtualenv Python: `rl/.venv/bin/python` -> `3.10.12`
- PyTorch inside the project env: `2.10.0+cu128`
- GPU visible to PyTorch: `NVIDIA GeForce RTX 5070 Ti`
- GPU memory reported by `nvidia-smi`: `16303 MiB`
- NVIDIA driver / CUDA runtime reported by `nvidia-smi`: `595.79` / `13.2`
- `uv` and `conda` are not on `PATH`

## Which Launcher To Use Now

Use `rl/run_autoresearch.sh` from WSL2 for the primary local workflow.

The shell wrapper is now aligned to this machine:

- prefers `rl/.venv/bin/python`
- writes to local `rl/research/...` paths
- uses `research/run_experiment.py` for `results.tsv` logging
- auto-reuses `research/best_run.json` when it exists
- defaults to the current best-known 30-minute PPO shape for this repo
- keeps `DummyVecEnv` as the default

The PowerShell wrappers still exist, but the validated path on this machine is the WSL2 bash flow.

## Environment Status

This repository already has a working `rl/.venv` on the current machine.

The environment checks performed on March 20, 2026 succeeded:

- `rl/.venv/bin/python` reports `Python 3.10.12`
- `torch.cuda.is_available()` is `True`
- the detected CUDA device is `NVIDIA GeForce RTX 5070 Ti`
- `pytest battleship_env/test_env.py agents/test_agents.py -q` passed (`26` tests)

If you need to reactivate the env:

```bash
cd ./rl
source .venv/bin/activate
```

## Smoke Test

From `rl/`:

```bash
source .venv/bin/activate
python -m pytest battleship_env/test_env.py agents/test_agents.py -q
```

## Running A Local Baseline Experiment

If you do not yet have a promoted `research/best_run.json` on this machine, start from scratch:

```bash
cd ./rl
TAG=baseline-local bash ./run_autoresearch.sh
```

This writes outputs under `rl/research/`:

- `research/results.tsv`
- `research/runs/<experiment-id>/train.log`
- `research/runs/<experiment-id>/summary.json`
- `research/best_run.json` when a run improves its ledger best

## Fine-Tuning From An Existing Baseline

If you already have a `best_model` checkpoint, pass it directly:

```bash
cd ./rl
TAG=phase5a-local \
BASELINE_MODEL=/absolute/path/to/best_model \
bash ./run_autoresearch.sh
```

## Fine-Tuning Directly From Hugging Face Hub

The bash launcher accepts the repo id directly:

```bash
cd ./rl
TAG=phase5a-hub \
BASELINE_REPO_ID=Hanks1234/battleship-ppo-phase5a \
bash ./run_autoresearch.sh
```

Or for the newer checkpoint:

```bash
cd ./rl
TAG=phase5b-hub \
BASELINE_REPO_ID=Hanks1234/battleship-ppo-phase5b \
bash ./run_autoresearch.sh
```

If the Hub repo stores a different filename, override it with `BASELINE_FILENAME=...`.

## Current Best Known Configuration

The best checked-in score is still `109.6` mean shots from:

- `research/mar18_phase5b_30min_results.tsv`
- run id: `20260318-201503-mar18-phase5b-30min-nepoch1-entfinal0002`

That best-known configuration remains:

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
- `time_budget=1800s`
- `eval_freq=10000`
- `n_eval_episodes=10`
- `use_subproc=false`

Recent WSL2 runs on the RTX 5070 Ti are faster but do not justify larger default rollouts by themselves:

- the current `4 x 128 x 128` family reached about `787k` completed timesteps in `30` minutes on this machine
- recent `8 x 512 x 1024` CUDA runs reached about `1.21M` timesteps in `30` minutes, but their `eval/mean_shots` regressed into the `116-121` range

So the launcher defaults stay on the `4 / 128 / 128 / 1` shape even though the GPU is much larger now.

## Device Choice On This Machine

The split is still:

- environment stepping on CPU
- PPO forward/backward/update on the selected training device

For this machine:

- `DEVICE=auto` is the default
- best-score single-worker runs should prefer `DEVICE=cuda`
- `USE_SUBPROC=0` remains the default

Inference from the current code path:

- time-budgeted or finetuning runs with the default PPO shape will resolve to CUDA automatically under `DEVICE=auto`
- a fresh RTX 5070 Ti CPU-vs-CUDA benchmark has not yet been checked into the repo, so `DEVICE=cuda` remains the explicit safe choice for long runs

## Recommended 10M Long Run

If `research/best_run.json` already points at the baseline you want, you can omit `BASELINE_MODEL`.
Otherwise pass it explicitly:

```bash
cd ./rl
TAG=mar20-10m-bestcfg-cuda \
DESCRIPTION="10M single-worker cuda from best-known 109.6 config on WSL2" \
BASELINE_MODEL=/absolute/path/to/best_model \
RESULTS_TSV=mar18_phase5b_30min_results.tsv \
RUNS_DIR=mar20_tmux_10m_runs \
TIME_BUDGET_SECONDS=0 \
TOTAL_TIMESTEPS=10000000 \
N_ENVS=4 \
N_STEPS=128 \
BATCH_SIZE=128 \
N_EPOCHS=1 \
LR=1e-5 \
GAMMA=0.995 \
CLIP_RANGE=0.05 \
ENT_COEF=0.002 \
ENT_COEF_FINAL=0.0002 \
REWARD_PRESET=efficiency_v2_infogain \
ENEMY_MOVE_PROB=0.02 \
ENEMY_MOVE_MAX=3 \
EVAL_FREQ=50000 \
EVAL_EPISODES=10 \
SEED=42 \
DEVICE=cuda \
bash ./run_autoresearch.sh
```

Notes for this long run:

- keep it to one worker if the goal is the best single result
- keep `USE_SUBPROC=0`
- use the lower-eval-overhead `50000 x 10` setting
- keep writing into `mar18_phase5b_30min_results.tsv` if you want `best_run.json` to promote only real improvements over `109.6`
- with the recent WSL2 throughput numbers, expect roughly `6-7` hours for `10M` timesteps with the `4 / 128 / 128 / 1` family

## Recommended Next Command

For a quick pipeline validation:

```bash
cd ./rl
TAG=smoke \
TIME_BUDGET_SECONDS=120 \
TOTAL_TIMESTEPS=200000 \
N_ENVS=4 \
N_STEPS=128 \
BATCH_SIZE=128 \
EVAL_FREQ=5000 \
EVAL_EPISODES=5 \
bash ./run_autoresearch.sh
```

That is short enough to validate the WSL2-local pipeline without committing to a full research budget.
