# Battleship RL Autoresearch Program

This document adapts the ideas from the top-level [`autoresearch`](./../autoresearch/README.md) project to the Battleship PPO training stack.

## Goal

Run many short, comparable RL experiments with a fixed wall-clock budget, log the result automatically, and keep iterating toward a lower `best_eval_mean_shots` score.

Lower is better.

## Core Mapping From `autoresearch`

- Fixed 5-minute training in `autoresearch`
  becomes fixed wall-clock PPO budgets via `--max_wall_time_seconds`.
- `val_bpb`
  becomes `best_eval_mean_shots` from `training.train`'s masked evaluation callback.
- `results.tsv`
  stays `results.tsv`, but now tracks RL experiment outcomes.
- Single file mutation
  becomes a small RL surface area: prefer `training/train.py`, `training/reward.py`, and `battleship_env/env.py`.

## In-Scope Files

- `rl/training/train.py`: PPO hyperparameters, callbacks, checkpointing, summary output.
- `rl/training/reward.py`: reward shaping presets.
- `rl/battleship_env/env.py`: observation/action/reward dynamics.
- `rl/research/run_experiment.py`: fixed-budget experiment runner and results logger.

## Out-Of-Scope Files

- `rl/evaluation/evaluate.py`: treat this as the reference evaluation harness.
- Java/Spring integration files under `src/main/java/...`: these are inference consumers, not research code.

## Recommended Loop

1. Establish a baseline:

```bash
cd rl
python research/run_experiment.py --tag baseline -- --n_envs 8 --total_timesteps 500000
```

2. Try one idea at a time:
- reward preset changes
- entropy schedule changes
- `n_steps` / `batch_size` / `gamma`
- sonar-enabled training with `--no_fire_only`
- enemy movement curriculum

3. Read the experiment ledger:

```bash
cd rl
column -t -s $'\t' research/results.tsv
```

4. Promote only changes that improve `best_eval_mean_shots`.

## Experiment Output

Each run writes:

- `rl/research/runs/<experiment-id>/train.log`
- `rl/research/runs/<experiment-id>/summary.json`
- `rl/research/results.tsv`
- `rl/research/best_run.json` when a new best run is found

## Practical Guidance

- Keep budgets fixed when comparing experiments.
- Use the same Python interpreter/environment that already has Torch and SB3 installed.
- Change one variable cluster at a time.
- Prefer evaluation frequency that gives at least a few eval checkpoints within the chosen budget.
- Do not push to the Hub during rapid local search unless that is the explicit goal.
