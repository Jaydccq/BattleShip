# Mar 18 Phase5b 30-Minute RL Autoresearch Setup

Branch: `codex/rl-autoresearch-mar18`

Baseline checkpoint:

`C:\Users\18050\Desktop\BattleShip\rl\research\formal_phase5b_5min_runs\20260318-154352-formal-phase5b-5min-baseline\model\best_model\best_model`

Fresh results ledger:

`C:\Users\18050\Desktop\BattleShip\rl\research\mar18_phase5b_30min_results.tsv`

Per-run output directory:

`C:\Users\18050\Desktop\BattleShip\rl\research\mar18_phase5b_30min_runs`

Recommended baseline launch command on this machine:

```powershell
cd C:\Users\18050\Desktop\BattleShip\rl
.\run_autoresearch.ps1 `
  -Tag mar18-phase5b-30min-baseline `
  -Description "formal 30min baseline from local best 114.6 checkpoint on RTX2060 6GB" `
  -BaselineModel "C:\Users\18050\Desktop\BattleShip\rl\research\formal_phase5b_5min_runs\20260318-154352-formal-phase5b-5min-baseline\model\best_model\best_model" `
  -ResultsTsv "mar18_phase5b_30min_results.tsv" `
  -RunsDir "mar18_phase5b_30min_runs" `
  -TimeBudgetSeconds 1800 `
  -TotalTimesteps 5000000 `
  -NEnvs 4 `
  -NSteps 128 `
  -BatchSize 128 `
  -NEpochs 2 `
  -Lr 1e-5 `
  -Gamma 0.995 `
  -ClipRange 0.05 `
  -EntCoef 0.002 `
  -EntCoefFinal 0.0005 `
  -RewardPreset efficiency_v2_infogain `
  -EnemyMoveProb 0.02 `
  -EnemyMoveMax 3 `
  -EvalFreq 10000 `
  -EvalEpisodes 10 `
  -UseSubproc:$false `
  -FireOnly:$false `
  -UseRewardNorm:$true `
  -ProgressBar:$false
```

Notes:

- This keeps the same stable local PPO settings that already produced `114.6` in the 5-minute series.
- `UseSubproc` stays off on this Windows machine because `DummyVecEnv` has been the reliable path here.
- `run_autoresearch.ps1` normalizes a leading `research\` or `research/` if you pass one by habit, so future runs still land in the intended one-level `rl\research\...` paths.
- `run_autoresearch.ps1` writes each run into a timestamped subdirectory and updates `research\best_run.json` if the new series improves its own ledger best.
