import sys
sys.path.insert(0, '/root/autodl-tmp/BattleShip/rl')
import numpy as np
import gymnasium as gym
import battleship_env
from sb3_contrib.common.wrappers import ActionMasker

def _mask_fn(env):
    return env.unwrapped.action_masks()

SONAR_CENTERS = [
    (4, 3),
    (10, 7),
    (16, 3),
]

def sonar_smart_expert_action(env, step_count, sonar_used):
    raw = env.unwrapped
    h, w = raw.board_height, raw.board_width
    board_cells = h * w
    unfired = raw._unfired.flatten().astype(bool)

    # Phase 0: Use sonar first (3 turns)
    if sonar_used < 3 and raw.sonar_remaining > 0:
        cr, cc = SONAR_CENTERS[sonar_used]
        return board_cells + cr * w + cc

    # Phase 2: Target mode (unsunk hits exist)
    unsunk_hits = (raw._hits > 0.5) & (raw._sunk_cells < 0.5)
    if unsunk_hits.any():
        candidate_scores = np.zeros(h * w, dtype=np.float32)
        hit_rows, hit_cols = np.where(unsunk_hits)
        for r, c in zip(hit_rows, hit_cols):
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and unfired[nr * w + nc]:
                    candidate_scores[nr * w + nc] += 1.0
        if candidate_scores.max() > 0:
            return int(np.argmax(candidate_scores))

    # Phase 1: Hunt mode - use occupancy weighted by sonar density
    occupancy = raw._get_occupancy()
    sonar_density = raw._sonar_density

    boost = np.ones((h, w), dtype=np.float32)
    scanned = raw._sonar_scanned > 0.5
    boost[scanned] = 1.0 + sonar_density[scanned] * 5.0
    zero_density_scanned = scanned & (sonar_density < 0.01)
    boost[zero_density_scanned] = 0.3

    priority = occupancy * boost
    priority_flat = priority.flatten()
    priority_flat[~unfired] = -1.0
    return int(np.argmax(priority_flat))


shots_list = []
sonar_list = []
for ep in range(500):
    env = gym.make('BattleshipV2-v0', fire_only=False, enemy_move_prob=0.0, enemy_move_max=0)
    env = ActionMasker(env, _mask_fn)
    obs, info = env.reset(seed=1000+ep)
    done = False
    step_count = 0
    sonar_used = 0
    while not done:
        action = sonar_smart_expert_action(env.env, step_count, sonar_used)
        if action >= env.env.unwrapped.board_height * env.env.unwrapped.board_width:
            sonar_used += 1
        obs, reward, terminated, truncated, info = env.step(action)
        step_count += 1
        done = terminated or truncated
    shots_list.append(info['total_shots'])
    sonar_list.append(info['total_sonars'])
    env.close()

shots = np.array(shots_list)
sonars = np.array(sonar_list)
print(f'Sonar-Smart Expert (500 eps, no enemy move):')
print(f'  mean={shots.mean():.1f}, median={np.median(shots):.0f}')
print(f'  min={shots.min()}, max={shots.max()}, std={shots.std():.1f}')
print(f'  <100: {(shots < 100).sum()}/500 ({(shots < 100).mean()*100:.0f}%)')
print(f'  <90:  {(shots < 90).sum()}/500 ({(shots < 90).mean()*100:.0f}%)')
print(f'  <80:  {(shots < 80).sum()}/500 ({(shots < 80).mean()*100:.0f}%)')
print(f'  avg_sonar={sonars.mean():.1f}')

# With enemy moves
shots_em = []
for ep in range(200):
    env = gym.make('BattleshipV2-v0', fire_only=False, enemy_move_prob=0.02, enemy_move_max=3)
    env = ActionMasker(env, _mask_fn)
    obs, info = env.reset(seed=2000+ep)
    done = False
    step_count = 0
    sonar_used = 0
    while not done:
        action = sonar_smart_expert_action(env.env, step_count, sonar_used)
        if action >= env.env.unwrapped.board_height * env.env.unwrapped.board_width:
            sonar_used += 1
        obs, reward, terminated, truncated, info = env.step(action)
        step_count += 1
        done = terminated or truncated
    shots_em.append(info['total_shots'])
    env.close()

shots_em = np.array(shots_em)
print(f'\nWith enemy moves (200 eps):')
print(f'  mean={shots_em.mean():.1f}, median={np.median(shots_em):.0f}')
print(f'  <100: {(shots_em < 100).sum()}/200 ({(shots_em < 100).mean()*100:.0f}%)')
