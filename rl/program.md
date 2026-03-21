# RL Autoresearch — Battleship PPO

Autonomous experiment loop for Battleship RL. You modify reward/hyperparameter configs,
run a short fixed-budget training, check if mean_shots improved, keep or discard, repeat.
你可以查看git history来得到你要尝试的config和轮次
---

## Setup

Before starting, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar18`).
   The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current main.
3. **Read context files** (do not modify these):
   - `training/reward.py` — reward presets
   - `battleship_env/env.py` — environment, sonar/reward logic
   - `training/callbacks.py` — TimeBudgetCallback (controls run duration)
   - `training/train.py` — training entry point, argparse
4. **Identify the baseline model**: the current best checkpoint to start from.
   Default: `/root/autodl-tmp/battleship_models_phase5a/best_model/best_model`
   Confirm this path with the user before starting.
5. **Initialize results.tsv**: create it with just the header row (see format below).
6. **Confirm** setup looks good, then begin.

---

## What you can modify

**You edit only these two files:**
- `training/reward.py` — add or modify reward preset values
- `run_autoresearch.sh` — the experiment launch script (hyperparams passed as CLI args)

**Do NOT modify:**
- `battleship_env/env.py` — environment logic (structural changes need human review)
- `training/train.py` — training core
- `training/callbacks.py` — callback system
- `evaluation/evaluate.py` — evaluation harness (ground truth metric)

---

## Experiment time budget

Each run trains for a **fixed time budget of 30 minutes** wall clock
(excluding startup). The `TimeBudgetCallback` enforces this:

```python
TimeBudgetCallback(max_seconds=1800)
```

This makes experiments directly comparable regardless of what you change.
~2 experiments/hour, ~16 experiments overnight.

---

## Running an experiment

The launch script is `run_autoresearch.sh`. It must:
1. Load the **baseline model** (the best checkpoint so far — update this as you advance)
2. Pass `--time_budget 1800` so `TimeBudgetCallback` stops training at 30 min
3. Save to a fresh `model_dir` (e.g. `/root/autodl-tmp/autoresearch_<tag>_<n>/`)
4. Redirect all output to `run.log`

Template:
```bash
PYTHONUNBUFFERED=1 python -m training.train \
  --load_model <BASELINE_MODEL> \
  --max_wall_time_seconds 1800 \
  --n_envs 64 \
  --n_steps 512 \
  --batch_size 1024 \
  --n_epochs <N_EPOCHS> \
  --gamma 0.995 \
  --clip_range <CLIP_RANGE> \
  --lr <LR> \
  --ent_coef <ENT_COEF> \
  --ent_coef_final <ENT_COEF_FINAL> \
  --reward_preset <PRESET> \
  --lr_schedule constant \
  --use_reward_norm \
  --no_fire_only \
  --enemy_move_prob 0.02 \
  --enemy_move_max 3 \
  --use_subproc \
  --progress_bar \
  --model_dir /root/autodl-tmp/autoresearch_<tag>_<n> \
  --log_dir /root/autodl-tmp/autoresearch_logs_<tag>/<n> \
  > run.log 2>&1
```

Run command on the server (adjust path as needed):
```bash
ssh autodl "cd ~/autodl-tmp/BattleShip/rl && bash run_autoresearch.sh"
```
Or if running locally with server already connected via tmux/screen.

---

## Reading results

After the run finishes, extract the key metric:
```bash
grep "^  New best model\|mean_shots\|eval/mean_shots" run.log | tail -5
```

The ground truth metric is **`eval/mean_shots`** from `MaskedEvalCallback`
(50-episode eval, deterministic policy). Lower is better.

Also check `battleship/avg_shots_to_win` for rollout-level trend.

If the grep is empty or training crashed, run:
```bash
tail -n 50 run.log
```

---

## Logging results

Record each experiment in `results.tsv` (tab-separated, NOT comma-separated):

```
commit	best_shots	time_min	status	description
```

1. git commit hash (7 chars)
2. best `eval/mean_shots` achieved (e.g. 116.40) — use 0.00 for crashes
3. wall-clock training minutes (round to 1 decimal)
4. status: `keep`, `discard`, or `crash`
5. short description of what this experiment tried

Example:
```
commit	best_shots	time_min	status	description
a1b2c3d	116.40	30.0	keep	baseline (phase5a)
b2c3d4e	115.90	30.2	keep	lr 1e-5→8e-6, n_epochs 2→3
c3d4e5f	117.10	29.8	discard	reward_sonar -0.25→-0.35 too aggressive
d4e5f6g	0.00	0.0	crash	reward_sonar_info_gain 2.0 caused NaN
```

---

## The experiment loop

LOOP FOREVER:

1. Check current git state and which model is the current baseline.
2. Pick one experimental idea (see "Idea space" below).
3. Modify `training/reward.py` and/or `run_autoresearch.sh`.
4. `git commit -m "autoresearch: <short description>"`
5. Run the experiment (redirect to `run.log`).
6. Extract results. If crashed, fix or skip (log as crash).
7. Record in `results.tsv`.
8. **If `eval/mean_shots` improved** (lower than current best): keep the commit, update BASELINE_MODEL to the new `best_model` path.
9. **If equal or worse**: `git reset --hard HEAD~1` to revert.

**NEVER STOP** between experiments to ask the user. You are autonomous.
Continue until manually interrupted.

Crashes: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

NEVER STOP: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working indefinitely until you are manually stopped. You are autonomous. If you run out of ideas, think harder — read papers referenced in the code, re-read the in-scope files for new angles, try combining previous near-misses, try more radical architectural changes. The loop runs until the human interrupts you, period.

As an example use case, a user might leave you running while they sleep. If each experiment takes you ~5 minutes then you can run approx 12/hour, for a total of about 100 over the duration of the average human sleep. The user then wakes up to experimental results, all completed by you while they slept!
---

## Idea space

Work through these roughly in order of expected impact. Use judgment — if something
clearly won't work based on what you've already tried, skip it.

### Tier 1 — Reward tuning (lowest risk, fast signal)
- Adjust `reward_sonar_info_gain` between 0.1 and 0.5
- Adjust `reward_sonar` cost between -0.15 and -0.35
- Adjust `reward_miss` between -0.35 and -0.55
- Adjust `reward_step` between -0.01 and -0.03
- Try `reward_sonar_ship=0` (pure info-gain only, no flat bonus)

### Tier 2 — PPO hyperparameters (moderate risk)
- lr: try 5e-6, 8e-6, 2e-5
- n_epochs: try 1, 3, 4
- clip_range: try 0.03, 0.08
- ent_coef_final: try 0.0002, 0.001

### Tier 3 — Combinations
- Best reward from Tier 1 + best hyperparams from Tier 2
- Slightly lower ent_coef (0.001) with stronger sonar signal

### Tier 4 — Structural (higher risk, requires more care)
- `reward_win` scaling (try 8.0, 15.0)
- `reward_sink` scaling (try 2.0, 4.0)
- New reward preset that rewards "sonar before first hit" differently

---

## Key constraints

- **`eval/mean_shots` is the only metric that counts.** `rollout/avg_shots` fluctuates;
  ignore it for keep/discard decisions.
- **Baseline is currently ~116.4 shots** (Phase5a best_model). Improvements of 0.3+
  shots are meaningful. Improvements of 0.1 are marginal — weigh complexity cost.
- **Sonar usage should stay at 3.0** (model already uses all 3 sonar). If it drops
  to <2.5, the reward change is suppressing sonar — that's bad, discard.
- **Simplicity criterion**: a 0.1 improvement that adds a hacky reward term isn't
  worth it. A 0.5 improvement from a clean change is definitely worth it.
- **Time budget is 30 min**. If a run exceeds 45 min wall clock, kill it and discard.
