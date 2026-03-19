# Mar 19 10M RL Long-Run Setup

Branch: `codex/rl-autoresearch-mar18`

Current best before this long run:

- `best_eval_mean_shots = 109.6`
- checkpoint:
  `C:\Users\18050\Desktop\BattleShip\rl\research\mar18_phase5b_30min_runs\20260318-201503-mar18-phase5b-30min-nepoch1-entfinal0002\model\best_model\best_model`

Chosen long-run strategy on this machine:

- single worker, not `c=2`
- `DummyVecEnv`
- train on `cuda`
- load the pretrained checkpoint on CPU first, then transfer weights into the live CUDA model
- keep the current best hyperparameters unchanged
- reduce eval overhead to `EvalFreq=50000`, `EvalEpisodes=10`

Why this is the current recommendation:

- `c=2` is useful for search throughput, but it makes two PPO jobs share one `RTX 2060 6GB`
- on this workstation, short benchmarks favored CUDA over CPU for this policy
- the local best `109.6` already came from the `n_envs=4 / n_steps=128 / batch=128 / n_epochs=1` family, so the safest 10M move is a long continuation run instead of another local hyperparameter sweep

Recommended launch command:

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

Outputs and monitoring:

- results ledger:
  `C:\Users\18050\Desktop\BattleShip\rl\research\mar18_phase5b_30min_results.tsv`
- per-run directory root:
  `C:\Users\18050\Desktop\BattleShip\rl\research\mar19_10m_runs`
- current launched run:
  `C:\Users\18050\Desktop\BattleShip\rl\research\mar19_10m_runs\20260319-030645-mar19-10m-bestcfg-cuda`
- live training log:
  `C:\Users\18050\Desktop\BattleShip\rl\research\mar19_10m_runs\20260319-030645-mar19-10m-bestcfg-cuda\train.log`
- best-run pointer:
  `C:\Users\18050\Desktop\BattleShip\rl\research\best_run.json`

Practical note:

- the run is tracked in the existing main ledger on purpose, so a final score worse than `109.6` is recorded as `discard`, while a true improvement promotes itself into `best_run.json`
