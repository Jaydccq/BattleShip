# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

### Install
```bash
pip install -e .
# or
pip install -r requirements.txt
```

### Tests
```bash
python -m pytest battleship_env/test_env.py agents/test_agents.py -q
```

### Training
```bash
# Quick experiment (30-min wall-clock budget)
bash run_autoresearch.sh

# Full training run
bash run_train.sh

# Single training invocation example
python -m training.train \
  --reward_preset efficiency_v2_infogain_015 \
  --max_wall_time_seconds 1800 \
  --n_envs 8 \
  --device auto
```

### Evaluation
```bash
python -m evaluation.evaluate --model_path <path/to/model.zip>
bash eval_multiseed.sh
```

### Research experiment runner
```bash
python research/run_experiment.py --reward_preset <name> --tag <description>
```

## Architecture

### Training Pipeline

```
MaskablePPO (sb3-contrib)
  └── DummyVecEnv / SubprocVecEnv
       └── ActionMasker(BattleshipEnv)
            ├── 11-channel observation space (hits, misses, unfired, sunk, sonar, occupancy maps)
            ├── 400-action space: 200 fire + 200 sonar (or 200 fire-only)
            └── Configurable reward shaping (11 parameters via reward preset)
  └── BattleshipCNN feature extractor
       └── 2 ResBlocks (32ch → 8ch → 256 features) + MLP [128,64]
  └── Callbacks: MaskedEvalCallback, TimeBudgetCallback, EntropyCoefficientCallback
```

**Key files:**
- `battleship_env/env.py` — Gymnasium environment; board state, action masking, reward computation
- `battleship_env/board.py` — Ship placement and hit detection
- `battleship_env/ship_shapes.py` — 10 ships: 2 Submarines, 3 Destroyers, 3 Battleships (T-shape), 2 Carriers (Z-shape, size 7)
- `training/train.py` — Entry point; all CLI flags, CNN extractor definition, device selection
- `training/reward.py` — All reward presets; to experiment, add a new preset here
- `training/callbacks.py` — `TimeBudgetCallback` (wall-clock stopping), `MaskedEvalCallback` (tracks `best_eval_mean_shots`), `EntropyCoefficientCallback` (cosine decay)
- `training/policy.py` — `BattleshipCNN` feature extractor
- `agents/heuristic_agent.py` — Smart baseline: search mode + target mode with sonar density
- `research/run_experiment.py` — Fixed-budget runner; logs to `research/results.tsv`

### Autoresearch Loop

The project uses a fixed-budget (30-min wall-clock) experiment loop. See `program.md` for the full protocol.

**Ground truth metric**: `best_eval_mean_shots` (lower is better). Meaningful improvement = ≥0.3 shots.
**Baseline**: ~109.6 mean shots (Phase5b local).
**Sonar constraint**: Sonar usage should stay ~3.0 (all 3 scans used per game).

Results are tracked in `research/results.tsv`:
```
commit   best_shots   time_min   status   description
```

**In-scope files for autoresearch**: `train.py`, `reward.py`, `env.py`, `run_experiment.py`
**Out-of-scope** (reference harness, do not modify): `evaluation/evaluate.py`

### Reward Presets

Defined in `training/reward.py`. The current experimental series is `efficiency_v2_infogain_*` with variants for `reward_sonar_info_gain` (0.15, 0.20, 0.25, 0.30) and `reward_miss` / `reward_step` variants. To add a new preset, add an entry to the `REWARD_PRESETS` dict.

### Device Selection

`--device auto` picks CPU vs CUDA based on workload. For pure wall-clock experiments, CPU is often preferred for env stepping. Override with `--device cpu` or `--device cuda`.

### Windows / Local Development

See `WINDOWS_AUTORESEARCH.md` for PowerShell-based local setup (CUDA wheels, parallel training). Scripts: `run_autoresearch.ps1`, `run_autoresearch_parallel.ps1`, `setup_windows_env.ps1`.
