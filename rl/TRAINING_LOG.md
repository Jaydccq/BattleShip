# Battleship AI Training Log

## Overview

**Goal**: Train an AI that plays Battleship on a 20x10 board with non-standard ships + sonar mechanic, targeting < 100 mean shots.

**Environment**:
- Board: 20 rows x 10 cols = 200 cells
- Fleet: 2 Submarines(2 cells, rectangle), 3 Destroyers(3 cells, rectangle), 3 Battleships(4 cells, T-shape), 2 Carriers(7 cells, Z-shape) = 10 ships, 39 ship cells
- Action space: Discrete(400) = 200 fire actions + 200 sonar actions
- Sonar: 3 uses per game, diamond radius 3, returns ship type counts in area
- Enemy ships can move (prob=0.02, max 3 moves per game)
- Observation: 11 channels (20x10): hits, misses, unfired, sunk, sonar_scanned, sonar_density, remaining ship fractions (sub/dest/bat/car), occupancy map

**Journey**: PPO (114) → MC Solver (90.8) → DAgger 11ch (104.6) → DAgger 15ch (100.9) → DRQN (failed)

---

## Phase 0: PPO Baseline (v10-v18) — FAILED at 114 shots

### Strategy
Use Proximal Policy Optimization (PPO) with a CNN policy network to learn Battleship strategy end-to-end from reward signals. The model sees the board state as an 11-channel image and outputs an action (fire or sonar at a specific cell).

### How it works
1. **Network**: `BattleshipCNN` — Conv2d(11,32,3) → 2x ResBlock(32) → Conv2d(32,8,1) → FC(1600,256) → MLP [128,64] → 400 actions. Uses action masking (MaskablePPO from sb3-contrib) to prevent firing at already-hit cells.
2. **Training loop**: 64-128 parallel environments (SubprocVecEnv), each playing games simultaneously. PPO collects rollouts (n_steps=2048 per env), then updates the policy using clipped surrogate loss. On-policy: data is discarded after each update.
3. **Reward shaping**: We tried many reward presets across 9 versions (v10-v18):
   - v10: Basic (hit=1.0, sink=10.0, win=100.0, miss=-0.1)
   - v11: Stronger hit signals (hit=3.0, sink=8.0, win=15.0) → **best result: 114.08**
   - v12-v13: Cosine LR schedule, longer training (15M-25M steps)
   - v14: Sonar-focused rewards (info_gain=0.2, sonar_ship=0.15)
   - v15: Adjacency rewards — **WRONG**: assumed model never uses sonar (it does, avg 3/game). Set adjacency=4.0 which rewarded missing near hits MORE than hitting.
   - v16: Added `reward_sonar_overlap` to env (penalizes re-scanning), sonar-constrained occupancy
   - v17: BC pretrain from scratch, then RL fine-tune → BC gave 131 shots (worse)
   - v18: Changed env observation to use sonar-constrained occupancy → 115.28 (no improvement)

### Why PPO failed — the 114 wall
1. **PPO is on-policy**: Every rollout is used once then discarded. Can't reuse the few high-quality experiences where the model played well. This wastes computation.
2. **No memory**: CnnPolicy processes a single observation frame. It can't remember which areas it already searched, what sonar revealed, or track partial hit patterns across time.
3. **114 = occupancy-greedy ceiling**: We tested a hand-coded BC expert that simply fires at the cell with highest occupancy probability + hunts adjacent to hits. It scores 114.2 — nearly identical to PPO's 114.08. This proves PPO converged to the same naive strategy as the heuristic. It can't discover anything better from reward signals alone.
4. **Consistent with literature**: The POPGym benchmark (NeurIPS 2023) shows that on Battleship-like POMDP tasks, PPO plateaus regardless of memory model architecture. The paper explicitly states this is likely "a problem with PPO, not the memory models."

### Key numbers
- Best model: v11_03, 114.08 eval mean shots
- 9 experiment versions (v10-v18), dozens of runs, all stuck at 114 ± 1
- Hardware: RTX 2080 Ti (11GB), 96-core Xeon, 375GB RAM
- GPU utilization: only 0-30% (bottleneck was CPU-side env stepping)

---

## Phase 1: MC Probability Heatmap Solver

### Strategy
Abandon end-to-end RL. Instead, use the classical Battleship solving approach: Monte Carlo sampling of valid fleet configurations + probability heatmap. This is what public Battleship solvers (battleship-calculator, DataGenetics) use.

### How it works — core algorithm

The solver maintains a belief about where ships might be, updated after every action:

**Step 1: State tracking** (`_sync_from_obs`)
- Parse the 11-channel observation to extract: which cells are blocked (miss or sunk), which are unfired, which have unsunk hits, how many of each ship type remain.

**Step 2: Action selection — two modes**

**Search mode** (no unsunk hits on board):
- **Analytical heatmap**: For each remaining ship type, enumerate ALL valid placements (position + orientation) that don't overlap blocked cells. For each placement, increment a counter for every unfired cell it covers. The resulting heatmap H(r,c) = total number of valid placements covering cell (r,c). Normalize to [0,1].
- **Parity filter**: Only consider cells matching the stride of the smallest remaining ship (e.g., checkerboard for submarines of size 2). Cells not matching parity get multiplied by 0.3.
- Fire at argmax(heatmap) among unfired cells.
- **Why this works**: Cells in the center of the board and near high-density areas have more valid placements covering them → higher probability of hiding a ship. This naturally produces a systematic search pattern without explicit programming.

**Hunt mode** (unsunk hits exist on board):
- **Monte Carlo fleet sampling**: Generate N (2000-5000) complete fleet configurations consistent with ALL constraints:
  1. All remaining ships must be placed without overlapping each other or blocked cells
  2. At least one ship must cover each unsunk hit cell
  3. Ships that can cover hits are placed first (weighted by how many hits they cover)
  4. Remaining ships placed randomly in free space
  5. If any constraint violated → reject, try again
- **Heatmap from samples**: H(r,c) = fraction of valid samples where cell (r,c) is covered by a ship.
- **Hit clustering bonus**: Group hits into connected clusters (union-find). For collinear clusters (same row/col), add +15 bonus to cells extending the line. For single hits, +5 to all 4 neighbors.
- **Shape-aware bonus**: Enumerate all ship placements (including T-shape and Z-shape) that cover ALL hits in a cluster. Cells in those placements get +3 bonus each.
- **Why this works**: The MC samples that cover existing hits naturally concentrate probability around those hits. The heatmap becomes peaked near hit clusters, forcing the solver to "hunt" without explicit hunt logic.

**Step 3: Sonar decision**
- v2: Use all 3 sonars in first 3 turns. Pick centers maximizing heatmap-weighted coverage of unfired+unscanned cells.
- v3: Use 2 sonars upfront + reserve 1 for "emergency" when hunt mode gets stuck (5+ adjacent misses without sinking). Emergency sonar centers on the unsunk hit cluster.

### Optimizations across versions

**v1 → v2** (107.7 → 105.1):
- Sonar-constrained occupancy: If sonar shows density=0 in a diamond, ALL cells in that diamond are treated as blocked for placement counting. This eliminates huge swaths of the board from search.
- Parity filtering in search mode
- Hit clustering with collinear extension bonus
- Sonar placement using heatmap probability weighting instead of raw cell count

**v2 → v3** (105.1 → 102.6):
- Dynamic MC samples: 5000 samples in hunt mode (up from 2000), 4-second time budget
- Shape-aware hit extension: T/Z-shape completion bonus using actual `get_ship_coords` geometry
- Adaptive sonar timing: 2 upfront + 1 emergency
- Relaxed MC sampling: After 3 consecutive failures, accept samples covering at least half the hits
- Hunt misses reduced from 21.0 to 18.9 per game

**v4 (search optimization) — REVERTED**: Tried MC sampling in search mode (for inter-ship exclusion), entropy-based sonar, density boost. Result: 106.7 (worse). The analytical heatmap is already near-optimal for search mode.

**v5: Per-type sonar channels** (102.6 → 100.2 on 200 games):
- The env's `sonar_scan()` returns per-type counts (Sub/Des/Bat/Car) but observation only stored total density. Added 4 new channels (11-14) carrying per-type density.
- MC solver filters placements: if ALL cells of a placement fall in a scanned area where that ship type has density=0, the placement is rejected.
- This is much more precise than just blocking density=0 areas for ALL types.

**v6: Shape bonus + parity optimization** (parallel experiments, 500-game verified → **90.8**):
Used parallel experiment framework (9 variants × 200-300 games on 96-core server) to systematically test parameters:

*Round 1 (9 experiments):* `3_sonar_upfront` (98.5) and `shape_bonus_6` (98.8) won. Shape bonus reduces hunt misses by improving T/Z-shape tracking.

*Round 2 (9 experiments on shape_bonus=6):* `shape_bonus_15` (95.3, hunt_miss=14.2) was the clear winner. Stronger shape completion bonus helps the solver track non-linear ship shapes.

*Round 3 (9 experiments on shape_bonus=15):* `no_parity` (90.4, 50% <90!) was the biggest surprise. Parity filtering (checkerboard pattern) assumes line-shaped ships, but T-shape Battleships and Z-shape Carriers break parity. Removing it lets the heatmap accurately reflect all valid placements.

*Final autonomous agent optimizations (12 experiments):*
- Shape bonus increased to 25 (from 15)
- Direction bonus removed (MC heatmap + shape completion alone is better)
- Combined: ~90 shots

### Performance progression
```
MC Solver v1 (200g): mean=107.7   (basic MC + analytical)
MC Solver v2 (200g): mean=105.1   (+sonar constraints, +parity, +hit clustering)
MC Solver v3 (200g): mean=102.6   (+shape bonus, +adaptive sonar, +5000 hunt samples)
MC Solver v5 (200g): mean=100.2   (+per-type sonar channels)
MC Solver v6 (500g): mean=95.5    (+shape_bonus=6)
MC Solver v7 (500g): mean=90.8    (+shape_bonus=25, no parity, no direction bonus)
```

### Diagnostic breakdown (100 games, v7)
```
First hit turn: ~6 (3 sonar + ~3 search shots)
Search shots between ships: ~4 mean
Extra shots to sink after first hit: ~1.8 mean
Hunt misses: ~15 per game
```

### Speed
- v2: ~6s/game, v7: ~9s/game (more samples in hunt)
- Single-threaded CPU, no GPU needed

---

## Phase 2: Expert Dataset Collection

### Strategy
Record the MC solver playing 1000 games with rich per-step metadata. This dataset serves as expert demonstrations for training neural networks via imitation learning.

### How it works (`rl/training/collect_expert_data.py`)

1. Run MC solver (n_samples=2000) playing 1000 games against the env
2. At each step, call `solver.act_with_info(obs)` which returns:
   - The chosen action (int)
   - The full heatmap (200-dim float array — probability for each fire cell)
   - Phase tag (sonar/search/hunt)
   - Top-10 actions and their scores
3. Record the observation, action mask, expert action, heatmap, and metadata
4. Save as compressed numpy archive (.npz)

### Why store the heatmap (not just the action)
The heatmap is the solver's probability distribution over fire cells. Storing it enables:
- **Soft target distillation**: Instead of hard one-hot labels, the NN learns the full distribution (KL divergence loss). This teaches "cell A is 80% likely, cell B is 60% likely" instead of just "fire at cell A."
- **Ranking**: The model learns relative ordering of candidates, not just the argmax.
- **Generalization**: Soft labels provide more gradient signal per training step.

### Dataset stats
```
v2 Expert: 1000 games, 108,148 steps, mean=105.1 shots, 62 MB
v3 Expert: 1000 games, 106,743 steps, mean=103.8 shots, 63 MB
Phase distribution: sonar=2.8%, search=50%, hunt=48%
```

---

## Phase 3: BC Warm Start

### Strategy
Behavioral Cloning: train a neural network to imitate the MC solver's actions via supervised learning. This gives the NN a reasonable starting policy before online fine-tuning.

### How it works (`rl/training/bc_from_expert.py`)

1. **Load expert data** (108K observation-action pairs from Phase 2)
2. **Load existing PPO model** (114-shot v11_03 — already has trained CNN features)
3. **Build soft targets**: For each step, create a 400-dim target distribution:
   - Fire actions: blend 70% heatmap softmax (temperature=2.0) + 30% one-hot on expert action
   - Sonar actions: pure one-hot (heatmap doesn't cover sonar cells)
4. **Training**:
   - Loss = 0.3 × hard_CE(logits, expert_action, weights) + 0.7 × KL(logits, soft_target)
   - Phase weighting: hunt steps weighted 2.0, sonar 1.5, search 1.0 (hunt matters most)
   - Optimizer: Adam with cosine LR schedule
   - Optional: freeze CNN (only train policy head MLP) to prevent forgetting fire strategy

### Attempts and results

**Attempt 1: BC from scratch** (new model, no pretrained weights)
- 20 rounds × 50K steps, fire_only=False, 400-dim action space
- Result: 131 mean shots, 22.4% accuracy
- **Why it failed**: 400-dimensional action space is too large for cross-entropy from a random initialization. The model can't discover the right cells among 400 options from supervised signal alone.

**Attempt 2: BC fine-tune, frozen CNN** (load 114-shot model, freeze feature extractor)
- 30 epochs on 108K steps, LR=3e-4, soft targets
- Result: 118 mean shots, 24.2% accuracy, top-5=51.3%
- **Why it partially failed**: Frozen CNN means only the policy head MLP [128,64,400] is trainable. This small network can't express the MC solver's strategy. Also, retraining the fire action head disrupted the existing fire strategy (catastrophic forgetting of PPO-learned patterns).

### Key lesson
BC teaches the correct action distribution but can't handle **covariate shift**: the NN's own mistakes lead to states the expert never visited, causing compounding errors in closed-loop play. This is exactly what DAgger solves.

---

## Phase 4: DAgger (Dataset Aggregation) — BREAKTHROUGH

### Strategy
DAgger (Ross et al., 2011) fixes BC's covariate shift problem. Instead of only training on the expert's states, we let the **learner play** and ask the expert to label the **learner's states**. This way the training data covers the actual states the model visits, including its mistakes.

### How it works (`rl/training/dagger.py`)

Each DAgger round:

1. **Learner plays** 100 games using its current policy (closed-loop, deterministic)
2. **Expert labels**: At every state the learner visits, call the MC solver to get the expert's recommended action + heatmap. This is the key difference from BC — the states come from the learner, not the expert.
3. **Disagreement filter**: Only keep states where:
   - The learner's action differs from the expert's action, OR
   - The learner's confidence (max probability) is below a threshold (0.2-0.3)
   - This focuses training on the model's mistakes, not states it already handles well
4. **Aggregate**: Add new (state, expert_action, heatmap) pairs to the growing dataset (starts with the initial 108K BC expert data)
5. **Retrain**: Train the full network on the aggregated dataset for 3-5 epochs per round
   - Same loss as BC: 0.3 × hard_CE + 0.7 × KL(soft_target)
   - Same phase weighting: hunt=2.0, sonar=1.5, search=1.0
6. **Evaluate**: Run 50-game greedy eval, save if best

### Why DAgger works where BC fails
- **BC**: Trains on expert's game states → model makes mistakes → enters unseen states → errors compound
- **DAgger**: Trains on learner's actual states → model still makes mistakes → but next round, expert labels those mistake-states → model learns to recover from its own errors

### Key hyperparameter: freeze vs unfreeze CNN

**Frozen CNN** (20 rounds, LR=3e-4):
- Only policy head MLP is trainable
- Accuracy plateaued at 27% (MLP too small to express solver strategy)
- Best: 110.6, disagreement rate stayed at ~95%
- **Bottleneck**: The CNN features were optimized for PPO's objective, not for imitating the MC solver

**Unfrozen CNN** (20 rounds, LR=3e-5):
- Entire network trainable including CNN feature extractor
- Lower LR (3e-5 vs 3e-4) to avoid destructive updates to CNN
- Accuracy grew steadily: 25% → 39% → 54% → 66%
- Disagreement rate dropped: 10.8K → 6.1K per round
- Best: 102.1, final 200-game: 106.9
- **Why it works**: CNN learns new features specifically for the MC solver's strategy (sonar-constrained occupancy patterns, hunt mode geometry)

**Fine-tune from best** (30 rounds, LR=5e-6):
- Start from the unfrozen DAgger's best checkpoint (102.1)
- Even lower LR for precise refinement
- Best: 101.8 (Round 4)
- 500-game eval: **104.6 mean** (the authoritative number)

### Phase 4b: DAgger with v3 Expert Data
Re-collected expert data using MC solver v3 (102.6 mean, with adaptive sonar). Retrained DAgger from v2 best model.

- v3 Expert data: 103.8 mean (better than v2's 105.1)
- DAgger v3 best eval: 100.7 (Round 12 — first time below 101!)
- **But** 500-game comparison showed v3 model (105.8) was WORSE than v2 (104.6)
- **Root cause**: v3 expert's adaptive sonar (2 upfront + 1 emergency) confused the NN. It learned to use only 2.2 sonar per game instead of 3.0, losing valuable information.
- **Lesson**: When the expert's strategy is complex (conditional sonar timing), the NN may learn a corrupted version. Simpler expert strategies (always 3 sonar upfront) transfer better to imitation learning.

### Phase 4c: 15-Channel DAgger — BEST NN RESULT

**Key insight**: The env's sonar_scan returns per-type counts (Sub/Des/Bat/Car) but the 11-channel observation only stored total density. Added 4 new channels (11-14) carrying per-type sonar density. Upgraded CNN from Conv2d(11,32,3) to Conv2d(15,32,3), transferring old weights for first 11 channels.

**Model upgrade** (`training/upgrade_model_15ch.py`):
1. Load 11ch DAgger best model
2. Create new 15ch model with same architecture except first conv layer
3. Copy weights for 11 input channels, initialize 4 new channels with small random values
4. The new channels let the NN see which specific ship types sonar detected

**15ch DAgger training** (25 rounds, LR=3e-5, unfrozen CNN):
```
Init:      106.4 (15ch model starting point)
Round 6:   106.4 (first best)
Round 10:  104.1
Round 20:  102.3
Round 24:  101.1
Round 25:  99.8  ← first eval below 100!
```

**15ch DAgger fine-tune** (30 rounds, LR=3e-6, from best):
```
Round 1:   98.7
Round 10:  97.5  ← best eval!
Round 19:  97.8
Round 22:  99.2
Round 30:  99.6
Final 200g: 101.6
```

**500-game verification**:
```
15ch DAgger best: mean=100.9, median=99, min=63, max=171
  <100: 252/500 (50%), <90: 125/500 (25%)
```

**Why 15ch helps**: Per-type sonar channels let the NN learn type-specific search patterns. When sonar shows "0 submarines in this area", the 11ch model only saw reduced overall density. The 15ch model can specifically avoid searching for submarines there while still looking for carriers.

### Accuracy progression (unfrozen CNN, best run)
```
Round  1: acc=25.0% → model matches expert 1/4 of the time
Round  5: acc=32.8% → starting to learn hunt patterns
Round 10: acc=48.9% → learning search strategy
Round 15: acc=60.0% → most decisions correct
Round 20: acc=66.1% → 2/3 of decisions match expert
```

---

## Phase 5: DRQN / R2D2 (Recurrent Replay RL) — FAILED

### Strategy
Replace PPO with a value-based method that has memory (GRU) and experience replay. This addresses PPO's two weaknesses: no memory and no replay. Based on the R2D2 paper (Kapturowski et al., 2019).

### How it works

**Network** (`rl/training/drqn_network.py`):
```
Input: sequence of observations (batch, seq_len, 11, 20, 10)
  → CNN encoder (same architecture as DAgger, per-timestep)
  → GRU(256 → 256) processes the sequence
  → Dueling Q-head:
      Value stream:     Linear(256,128) → ReLU → Linear(128,1)
      Advantage stream: Linear(256,128) → ReLU → Linear(128,400)
      Q = V + (A - mean(A))
Output: Q-values for all 400 actions at each timestep
```
Total: 962K parameters.

**Replay buffer** (`rl/training/episode_replay.py`):
- Stores complete episodes (not single transitions)
- Prioritized by max TD error (proportional priority, alpha=0.9)
- When sampling, extracts subsequences of length 40 with 10-step burn-in prefix
- Burn-in: replay the first 10 steps through GRU without gradient to warm up hidden state
- N-step returns (n=5): R = r_t + gamma*r_{t+1} + ... + gamma^4*r_{t+4} + gamma^5*Q(s_{t+5})
- Mixed buffer: 50% expert episodes (from MC solver) + 50% self-play episodes

**Training loop** (`rl/training/train_drqn.py`):
1. Pre-fill buffer with 1000 MC expert episodes (replay through env to get rewards)
2. Collect self-play episodes with epsilon-greedy (epsilon: 0.3 → 0.01 over 200K steps)
3. Sample mixed batches (expert ratio decays from 0.5 → 0.1)
4. Double DQN: online net selects actions, target net evaluates Q-values
5. Huber loss with importance sampling weights
6. Target network hard-sync every 2500 steps
7. Gradient clipping (max_norm=10)

**Transfer from DAgger**: Initialized the CNN encoder with DAgger's trained weights to start from a strong feature representation.

### Result: FAILED
```
Eval shots over training:
  10K steps:  179.5 (initial — CNN transfer helped somewhat)
  30K steps:  173.3 (best point — early learning)
  50K steps:  175.5 (starting to degrade)
  100K steps: 182.8 (catastrophic forgetting of CNN features)
  200K steps: 189.5 (near-random play)
  290K steps: 191.9 (fully degraded, random = 200)
```

### Why DRQN/R2D2 failed on this problem

1. **Catastrophic forgetting of CNN features**: DAgger's CNN was trained for policy gradient (output = action probabilities). Q-learning optimizes a different objective (output = Q-values for each action). The gradients from Q-learning destroyed the carefully learned CNN features within ~50K steps.

2. **400-action DQN is fundamentally harder**: In policy gradient, the network outputs one probability distribution. In DQN, it must output accurate Q-values for ALL 400 actions simultaneously. Getting even one action's Q-value wrong can cause bad decisions. This is known to scale poorly with action space size.

3. **Self-play data quality**: Even starting at epsilon=0.3, the self-play episodes are very poor quality (190+ shots). These dominate the replay buffer and dilute the expert data. The agent learns Q-values from mostly bad trajectories.

4. **Loss never converged**: TD loss oscillated between 1.2-1.4 after 100K steps, never decreasing. The target network and online network couldn't stabilize.

### Conclusion
Value-based methods (DQN/DRQN/R2D2) are not suitable for this Battleship variant due to the large discrete action space (400) and POMDP nature. Policy gradient + imitation (DAgger) is the correct approach.

---

## Final Summary

### All methods compared (500-game eval where available)

| Method | Mean Shots | <100 Rate | <90 Rate | Key Insight |
|--------|-----------|-----------|----------|-------------|
| PPO (v11_03) | 114.08 | ~15% | — | Occupancy-greedy ceiling |
| MC Solver v2 | 105.1 | 32% | 16% | Analytical + MC sampling |
| MC Solver v3 | 102.6 | 40% | 22% | +shape bonus, +adaptive sonar |
| MC Solver v5 | 100.2 | 46% | — | +per-type sonar channels |
| **MC Solver v7 (final)** | **90.8** | **74%** | **49%** | **+shape 25, no parity, no dir bonus** |
| BC (from scratch) | 131 | — | — | 400-dim too hard for CE |
| BC (fine-tune, frozen) | 118 | 8% | — | Soft target helped but limited |
| DAgger (frozen CNN) | 113.0 | 20% | — | 27% accuracy ceiling |
| DAgger (fine-tuned, v2, 11ch) | 104.6 | 36% | 18% | Previous best NN |
| DAgger (v3 expert, 11ch) | 105.8 | 33% | 15% | Worse sonar usage |
| **DAgger (15ch, v7 expert)** | **100.9** | **50%** | **25%** | **Best NN — 500-game verified** |
| DRQN/R2D2 | 173 best | 0% | — | Catastrophic forgetting |

### Enemy movement robustness (100-game eval per setting)

| Setting | MC Solver v3 | DAgger v2 NN |
|---------|-------------|-------------|
| Static (0% move) | **103.8** | 105.7 |
| Low (2%, max=3) | **109.8** | 110.6 |
| Medium (5%, max=5) | **113.0** | 119.7 |
| High (10%, max=5) | **115.3** | 122.1 |
| Extreme (15%, max=8) | **131.7** | 132.5 |

MC Solver is more robust to enemy movement because it recomputes the probability heatmap from scratch each turn — no assumptions about ship positions carry over. The NN relies on learned patterns that degrade when ships move unexpectedly.

Note: The enemy movement tests were run on MC Solver v3 (102.6). The optimized v7 (90.8) should perform even better.

### Production deployment
- **Game AI (default)**: MC Solver v7 via `predict_action.py --mode mc` (90.8 mean, no GPU, ~9s/turn)
- **Fast NN alternative**: DAgger 15ch via `predict_action.py --mode rl --model-path dagger_best` (100.9 mean, needs GPU, ~3ms/turn)
- Configuration in `application.properties`: `battleship.rl.mode=mc|rl`

### Theoretical limits
- Board: 200 cells, 39 ship cells, 3 sonar scans covering ~75 cells
- Perfect play (with oracle): ~39 shots (just the ship cells)
- Realistic lower bound: ~70-80 shots (requires near-perfect sonar + search)
- Our best: 90.8 (MC) / 100.9 (NN) — about 15-25 shots above theoretical min
- Remaining gap: ~15 shots from search (finding ships between sinks) + ~10 from hunt (tracking non-linear shapes)

### Optimization methodology
The final optimization round used a **parallel experiment framework**: 9 variant solvers run simultaneously on the 96-core server, each playing 200-300 games with different seeds. This tests multiple hypotheses in the same wall-clock time as one serial experiment (~30 min), achieving 9x throughput. An autonomous background agent also ran 12 sequential experiments independently, converging to similar conclusions.

---

## Files Reference

| File | Purpose | Used in |
|------|---------|---------|
| `rl/agents/mc_solver.py` | MC probability heatmap solver (v7, 90.8 mean) | Production AI, expert for DAgger |
| `rl/models/dagger_best.zip` | Best NN model (15ch, 100.9 mean, 500-game verified) | RL mode serving |
| `rl/training/upgrade_model_15ch.py` | Upgrade 11ch model to 15ch (CNN weight transfer) | Phase 4c |
| `rl/training/dagger_worker.py` | Parallel DAgger collection worker | Phase 4c |
| `rl/training/dagger_train_step.py` | DAgger training step (merge shards + train + eval) | Phase 4c |
| `rl/serving/predict_action.py` | Serving layer: stdin/stdout JSON, mc/rl modes | Java game integration |
| `rl/training/collect_expert_data.py` | Expert dataset collection from MC solver | Phase 2 |
| `rl/training/bc_from_expert.py` | BC with soft target distillation | Phase 3 |
| `rl/training/dagger.py` | DAgger training loop | Phase 4 |
| `rl/training/drqn_network.py` | DRQN: CNN→GRU→Dueling Q-head (962K params) | Phase 5 (failed) |
| `rl/training/episode_replay.py` | Prioritized episode replay buffer | Phase 5 (failed) |
| `rl/training/train_drqn.py` | R2D2-style DRQN training loop | Phase 5 (failed) |
| `rl/battleship_env/belief_fast.py` | Vectorized occupancy computation (6.4x faster) | All phases |

## Server
- AutoDL: `ssh -p 47025 root@region-42.seetacloud.com`
- GPU: RTX 2080 Ti (11GB), CPU: 96-core Xeon Platinum, RAM: 375GB
- Expert data v2: `/root/autodl-tmp/expert_data_static_1k.npz` (62MB)
- Expert data v3: `/root/autodl-tmp/expert_data_v3_1k.npz` (63MB)
- DAgger v2 best: `/root/autodl-tmp/dagger_finetune/dagger_best.zip`
