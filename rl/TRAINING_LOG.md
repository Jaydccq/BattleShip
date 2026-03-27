# Battleship AI Training Log

## Overview

Goal: Train an AI that plays Battleship on a 20x10 board with non-standard ships (T-shaped Battleship, Z-shaped Carrier) + sonar mechanic, targeting < 100 mean shots.

Board: 20 rows x 10 cols = 200 cells
Fleet: 2 Submarines(2), 3 Destroyers(3), 3 Battleships(4, T-shape), 2 Carriers(7, Z-shape) = 10 ships, 39 cells
Action space: Discrete(400) = 200 fire + 200 sonar
Sonar: 3 uses per game, diamond radius 3, returns ship type counts

---

## Phase 0: PPO Baseline (v10-v18) — FAILED at 114 shots

### What we tried
- PPO + CnnPolicy (MaskablePPO from sb3-contrib)
- 11-channel observation: hits, misses, unfired, sunk, sonar_scanned, sonar_density, remaining ship fractions (x4), occupancy map
- Extensive reward shaping across v10-v18:
  - v10: hit/sink/win rewards
  - v11: stronger hit rewards (hit=3.0, sink=8.0, win=15.0) → best result 114.08
  - v12-v13: cosine LR, longer training (15M-25M steps)
  - v14: sonar-focused rewards (info gain, ship bonus)
  - v15: adjacency rewards (WRONG — assumed model never uses sonar, which was false)
  - v16: added `reward_sonar_overlap` penalty to env, sonar-constrained occupancy
  - v17: BC pretrain from scratch → 131 shots (worse than PPO)
  - v18: sonar-constrained occupancy in env observation → 115.28 (no improvement)

### Why PPO failed
1. **PPO is on-policy** — can't reuse high-quality experience, wastes computation
2. **No memory** — CnnPolicy sees one frame, can't track search history
3. **114 is the occupancy-greedy ceiling** — BC expert (argmax occupancy + adjacent hunt) = 114.2, nearly identical to PPO's 114.08. The model converged to the same strategy as the heuristic.
4. **Consistent with literature** — POPGym paper shows PPO plateaus on Battleship-like POMDP tasks regardless of memory model

### Key metrics
- Best model: v11_03, 114.08 eval shots
- Training: 15M-25M steps, 64-128 envs, ~8-12 hours per experiment
- GPU: RTX 2080 Ti (barely used, env stepping was bottleneck)

---

## Phase 1: MC Probability Heatmap Solver

### Motivation
Public Battleship solvers use Monte Carlo fleet sampling + probability heatmaps, not end-to-end RL. This is the correct approach for structured search problems.

### Implementation (`rl/agents/mc_solver.py`)

**Algorithm:**
1. **State tracking**: Sync from observation — blocked cells, unfired cells, unsunk hits, remaining ships per type
2. **Search mode** (no unsunk hits): Analytical heatmap — for each ship type, enumerate all valid placements not overlapping blocked cells, count coverage per cell. Vectorized with numpy (`np.add.at`).
3. **Hunt mode** (unsunk hits exist): Monte Carlo sampling — sample N fleet configurations where ships must cover existing hits. Hit-constrained ships placed first (weighted by coverage), free ships placed randomly. Heatmap = coverage frequency.
4. **Sonar**: Used in first 3 steps at positions maximizing information gain (heatmap-weighted unfired+unscanned coverage)
5. **Action**: argmax(heatmap) among unfired cells

**Optimizations (v2):**
- Sonar-constrained occupancy: density=0 scanned areas treated as blocked
- Parity filtering: smallest remaining ship size determines search pattern stride
- Hit clustering: union-find groups hits, collinear extension bonus (+15), gap bonus (+10)
- Sonar info-gain: weight candidate centers by heatmap probability sum

### Performance
```
MC Solver v2 (200 games, static board):
  mean=105.1, median=105, min=69, max=133, std=13.8
  <100: 65/200 (32%), <90: 32/200 (16%)

MC Solver v2 (200 games, dynamic board, enemy_move_prob=0.02):
  mean=107.6, median=106, min=69, max=203, std=20.1
  <100: 71/200 (36%)
```

### Speed
- ~5-6 seconds per game (2000 MC samples)
- Single-threaded CPU, no GPU needed

### Env improvements made during this phase
- `reward_sonar_overlap` added to env.py (penalizes scanning already-known areas)
- `belief_fast.py`: vectorized occupancy computation, 6.4x faster than original
- Sonar-constrained occupancy in env's `_get_occupancy()`

---

## Phase 2: Expert Dataset Collection

### Implementation (`rl/training/collect_expert_data.py`)

Ran MC solver for 1000 games, recording at each step:
- observation (11, 20, 10)
- action_mask (400,)
- expert_action (int)
- heatmap (200,) — fire cell probability distribution
- top_k_actions (10,) and top_k_scores (10,)
- phase tag (0=sonar, 1=search, 2=hunt)
- metadata: remaining ships, sonar remaining, shots so far, game_id

### Dataset stats
```
Games: 1000
Total steps: 108,148
Mean shots: 105.1
Phase distribution: sonar=2.8%, search=49.5%, hunt=47.7%
File: expert_data_static_1k.npz (62 MB)
Collection time: 99 minutes (5.96s/game)
```

### Key design decision
Stored heatmap distribution (not just argmax action) to enable:
- Soft target distillation (KL loss)
- Ranking loss
- Better generalization than one-hot labels

---

## Phase 3: BC Warm Start (`rl/training/bc_from_expert.py`)

### First attempt: BC from scratch — FAILED (131 shots)
- Built new model, trained 20 rounds x 50K steps
- Result: 131 mean shots, 22.4% accuracy
- Problem: 400-dim action space too large to learn from scratch with cross-entropy

### Second attempt: BC fine-tune existing 114-shot model — PARTIALLY FAILED (118 shots)
- Loaded v11_03 (114 shots), froze CNN, trained policy head
- Soft target distillation: 70% heatmap softmax + 30% one-hot, temperature=2.0
- Phase-weighted loss: hunt=2.0, sonar=1.5, search=1.0
- 30 epochs on 108K steps
- Result: 118.0 mean shots, 24.2% accuracy, top-5 accuracy 51.3%
- Problem: frozen CNN limits expressiveness, fire strategy partially overwritten

### Lessons
- BC alone can't teach sonar without disrupting fire policy (catastrophic forgetting)
- Soft targets help (24.2% vs 22.4% accuracy) but not enough
- Need online correction (DAgger) to handle covariate shift

---

## Phase 4: DAgger — End-to-End (`rl/training/dagger.py`)

### Algorithm
Each round:
1. Current policy plays 100 games (closed-loop)
2. MC solver labels **every state the learner visits** (not the expert's states)
3. Filter: only keep states where learner disagrees with expert OR learner confidence < threshold
4. Aggregate new data into growing training set
5. Retrain on full dataset (soft target KL + hard CE, same as BC)

### Frozen CNN DAgger (20 rounds)
```
Init: 118.3 mean shots
Round 1:  115.0 (acc 23.8%)
Round 9:  106.1 (acc 45.7%)
Round 12: 104.9 (acc 54.3%)
Round 17: 102.1 (acc 63.0%)  ← best
Final 200-game eval: 113.0 mean, 41/200 < 100
Best: 110.6
```
- Accuracy rose from 24% to 27%, but plateaued
- Disagreement states stayed at ~10K/round (95% disagreement rate)
- Frozen CNN bottleneck: policy head MLP [128,64] can't express MC solver's strategy

### Unfrozen CNN DAgger (20 rounds) — BREAKTHROUGH
Key change: `--no_freeze_cnn` with lower LR (3e-5 vs 3e-4)

```
Init: 118.3 mean shots
Round 1:  111.4 (acc 25.0%)
Round 4:  109.7 (acc 30.3%)
Round 9:  106.1 (acc 45.7%)
Round 12: 104.9 (acc 54.3%)
Round 17: 102.1 (acc 63.0%)  ← best eval
Round 20: 103.7 (acc 66.1%)
Final 200-game eval: 106.9 mean, 62/200 < 100
Best: 102.1
```

### Fine-tuned DAgger (30 rounds from best model, LR=5e-6)
```
Init: 108.0
Round 4:  101.8  ← best overall
Round 15: 102.5 (med=100, 24/50 < 100)
Round 28: 102.4
Final 200-game eval: 107.0 mean, min=66
Best: 101.8
```

### Key observations
1. **Accuracy trajectory**: 25% → 39% → 54% → 66% (unfrozen CNN keeps improving)
2. **Disagreement rate drops**: 10.8K → 6.1K per round (model aligning with expert)
3. **Best single eval: 101.8** — first time a neural network approached MC solver (105.1)
4. **Median reached 100** in Round 15 of fine-tune — half of games under 100 shots
5. **Eval variance**: mean oscillates 102-108 across rounds (50-game eval noise)

---

## Phase 4b: DAgger with v3 Expert Data

Re-collected expert data with MC solver v3 (102.6 mean, better hunt + sonar) and retrained DAgger from the v2 best model.

### v3 Expert data: 103.8 mean (vs v2's 105.1)
### DAgger v3 Results (25 rounds, unfrozen CNN, LR=1e-5)
```
Round 2:  102.0 (fast convergence — v3 expert is better)
Round 12: 100.7 ← best eval (first time below 101)
Round 25: 103.0
```

### 500-game Fair Comparison (same seeds)
| Model | Mean | Median | <100 | <90 | Sonar | p90 |
|-------|------|--------|------|-----|-------|-----|
| **DAgger v2 (best)** | **104.6** | **106** | **36%** | **18%** | **3.0** | **123** |
| DAgger v3 | 105.8 | 106 | 33% | 15% | 2.2 | 125 |

**Conclusion**: v2 model is better despite v3 having a stronger expert. The v3 expert's adaptive sonar (2 upfront + 1 emergency) confused the NN — it learned to use only 2.2 sonar instead of 3.0, losing information. **v2 DAgger (dagger_finetune/dagger_best) remains the production NN model.**

---

## Final Summary of All Methods

| Method | Mean (500g) | Best Eval | <100 Rate | Notes |
|--------|------------|-----------|-----------|-------|
| PPO (v11_03) | 114.08 | ~114 | ~15% | Plateau, v13-v18 all failed |
| MC Solver v2 | 105.1 | — | 32% | Analytical + MC sampling |
| **MC Solver v3** | **102.6** | — | **40%** | +shape bonus, +adaptive sonar |
| BC (from scratch) | 131 | — | — | 400-dim too hard for CE |
| BC (fine-tune, frozen) | 118 | — | 8% | Soft target helped but limited |
| DAgger (frozen CNN) | 113.0 | 110.6 | 20% | 27% accuracy ceiling |
| DAgger (unfrozen, v2) | 106.9 | 102.1 | 31% | 66% accuracy |
| **DAgger (fine-tuned, v2)** | **104.6** | **101.8** | **36%** | **Best NN model** |
| DAgger (v3 expert) | 105.8 | 100.7 | 33% | Worse sonar usage |
| DRQN/R2D2 | 173 best | — | 0% | Catastrophic forgetting |

### Production Deployment
- **Game AI**: MC Solver v3 (`mode=mc`, 102.6 mean, no GPU needed)
- **Best NN**: DAgger v2 fine-tuned (`dagger_finetune/dagger_best.zip`, 104.6 mean)
- Both available via `predict_action.py --mode mc|rl`

---

## Next Step: Phase 5 — R2D2 (Recurrent Replay RL)

### Plan
Transfer DAgger best model (101.8) as initialization for a DRQN:
- Use DAgger's CNN weights to initialize DRQN's CNN encoder
- Add GRU layer for sequence memory (tracks search history, sonar results)
- Prioritized episode replay with burn-in
- Mixed expert + self-play buffer
- n-step returns + Double DQN

### Result: FAILED
Trained DRQN with DAgger CNN weights transferred. 297K/1M steps over ~8 hours.

```
Eval trend:
  10K:  179.5 shots (initial — CNN transfer helped)
  30K:  173.3 shots (best point)
  50K:  175.5 shots (starting to degrade)
  100K: 182.8 shots (catastrophic forgetting)
  200K: 189.5 shots (near-random)
  290K: 191.9 shots (fully degraded)
```

**Why it failed:**
1. **Catastrophic forgetting** — DAgger's CNN features (trained for policy gradient) were destroyed by Q-learning's different gradient landscape
2. **DQN doesn't suit 400-action spaces** — Q-values for 400 actions are much harder to learn than a single policy distribution
3. **Self-play quality** — even with epsilon=0.3 start, early self-play generated poor trajectories that polluted the replay buffer
4. **Loss plateau** — loss oscillated 1.2-1.4 without convergence after 100K steps

### Conclusion
DRQN/R2D2 is not viable for this problem with the current setup. The combination of large action space + POMDP + long episodes makes value-based methods impractical. **DAgger with MC solver expert remains the best NN approach (101.8 shots).**

### Implementation (preserved for reference)
- `rl/training/drqn_network.py` — CNN→GRU→Dueling Q-head (962K params)
- `rl/training/episode_replay.py` — Prioritized episode replay with burn-in
- `rl/training/train_drqn.py` — Training loop with expert pre-fill
- `rl/training/init_drqn_from_dagger.py` — CNN weight transfer from DAgger

---

## Files Created

| File | Purpose |
|------|---------|
| `rl/agents/mc_solver.py` | MC probability heatmap solver |
| `rl/training/collect_expert_data.py` | Expert dataset collection |
| `rl/training/bc_from_expert.py` | BC with soft target distillation |
| `rl/training/dagger.py` | Serial DAgger training |
| `rl/training/dagger_parallel.py` | Parallel DAgger (spawn-based) |
| `rl/training/bc_sonar_expert.py` | Sonar-smart BC expert |
| `rl/training/drqn_network.py` | DRQN: CNN→GRU→Dueling Q-head |
| `rl/training/episode_replay.py` | Prioritized episode replay buffer |
| `rl/training/train_drqn.py` | R2D2-style DRQN training loop |
| `rl/battleship_env/belief_fast.py` | Vectorized occupancy (6.4x faster) |

## Server Info
- AutoDL: `ssh -p 47025 root@region-42.seetacloud.com`
- GPU: RTX 2080 Ti (11GB)
- CPU: 96-core Xeon Platinum
- Expert data: `/root/autodl-tmp/expert_data_static_1k.npz` (62MB)
- DAgger best model: `/root/autodl-tmp/dagger_finetune/dagger_best.zip`
- DAgger unfrozen model: `/root/autodl-tmp/dagger_unfrozen/dagger_best.zip`
