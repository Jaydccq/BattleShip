"""Benchmark: original vs vectorized occupancy computation."""
import sys, time
sys.path.insert(0, '/root/autodl-tmp/BattleShip/rl')
import numpy as np
import gymnasium as gym
import battleship_env
from battleship_env.belief import compute_occupancy_map as compute_old
from battleship_env.belief_fast import compute_occupancy_map as compute_fast

# Set up a mid-game state
env = gym.make('BattleshipV2-v0', fire_only=False)
obs, _ = env.reset(seed=42)
for i in range(50):
    action = i * 4
    if action < 200:
        obs, _, done, _, _ = env.step(action)
        if done:
            break

raw = env.unwrapped
args = (raw.board_height, raw.board_width, raw.remaining_sizes,
        raw._misses, raw._sunk_cells, raw._unfired)

# Correctness check
occ_old = compute_old(*args)
occ_fast = compute_fast(*args)
diff = np.abs(occ_old - occ_fast).max()
print(f"Max difference: {diff:.6f} {'OK' if diff < 1e-6 else 'MISMATCH!'}")

# Warmup
for _ in range(100):
    compute_fast(*args)

N = 3000

# Benchmark old
start = time.perf_counter()
for _ in range(N):
    compute_old(*args)
t_old = (time.perf_counter() - start) / N * 1000

# Benchmark new
start = time.perf_counter()
for _ in range(N):
    compute_fast(*args)
t_new = (time.perf_counter() - start) / N * 1000

print(f"\nOld (Python loops): {t_old:.3f} ms/call")
print(f"New (numpy vectorized): {t_new:.3f} ms/call")
print(f"Speedup: {t_old/t_new:.1f}x")

# Test at different game stages
for n_shots in [0, 20, 50, 80, 120]:
    env2 = gym.make('BattleshipV2-v0', fire_only=False)
    obs2, _ = env2.reset(seed=42)
    for i in range(n_shots):
        a = i * (200 // max(n_shots, 1)) % 200
        obs2, _, done, _, _ = env2.step(a)
        if done:
            break
    raw2 = env2.unwrapped
    args2 = (raw2.board_height, raw2.board_width, raw2.remaining_sizes,
             raw2._misses, raw2._sunk_cells, raw2._unfired)
    start = time.perf_counter()
    for _ in range(1000):
        compute_fast(*args2)
    t = (time.perf_counter() - start) / 1000 * 1000
    print(f"  {n_shots} shots: {t:.3f} ms/call")
