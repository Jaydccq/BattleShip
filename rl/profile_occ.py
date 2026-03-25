import sys, time
sys.path.insert(0, '/root/autodl-tmp/BattleShip/rl')
import numpy as np
import gymnasium as gym
import battleship_env
from battleship_env.belief import compute_occupancy_map, _precompute_placements

# Check how many placements per ship type
placements = _precompute_placements(20, 10)
for ship_type, pl in placements.items():
    total_cells = sum(len(coords) for coords in pl)
    avg = total_cells / len(pl)
    print(f"{ship_type}: {len(pl)} placements, avg {avg:.1f} cells each")

# Benchmark a single occupancy computation
env = gym.make('BattleshipV2-v0', fire_only=False)
obs, _ = env.reset(seed=42)

# Simulate 50 shots to get a mid-game state
for i in range(50):
    action = i * 4
    if action < 200:
        obs, _, done, _, info = env.step(action)
        if done:
            break

raw = env.unwrapped
# Time 1000 occupancy computations
start = time.perf_counter()
for _ in range(1000):
    occ = compute_occupancy_map(
        raw.board_height, raw.board_width,
        raw.remaining_sizes, raw._misses, raw._sunk_cells, raw._unfired
    )
elapsed = time.perf_counter() - start
ms_each = elapsed / 1000 * 1000
print(f"\n1000 occupancy calls: {elapsed:.3f}s ({ms_each:.2f}ms each)")
step_budget = 64 / 630 * 1000
print(f"At 630 FPS with 64 envs: {step_budget:.1f}ms per step budget")
print(f"Occupancy: {ms_each:.2f}ms = {ms_each/step_budget*100:.0f}% of budget (per env)")

# Check numba
try:
    import numba
    print(f"\nNumba available: {numba.__version__}")
except ImportError:
    print("\nNumba NOT available - will need to install")
