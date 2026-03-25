"""
Sonar expert v3: sonar-constrained occupancy.
Key insight: when sonar shows density=0 in a diamond, ALL cells in that
diamond can be treated as "blocked" for occupancy computation. This
eliminates huge swaths of the board from search, dramatically improving
the probability map accuracy.
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/BattleShip/rl')
import numpy as np
import gymnasium as gym
import battleship_env
from sb3_contrib.common.wrappers import ActionMasker
from battleship_env.belief import compute_occupancy_map

def _mask_fn(env):
    return env.unwrapped.action_masks()


def pick_sonar_center(raw):
    h, w = raw.board_height, raw.board_width
    best_center = None
    best_score = -1
    for r in range(h):
        for c in range(w):
            score = 0
            for dr in range(-3, 4):
                for dc in range(-3, 4):
                    if abs(dr) + abs(dc) > 3:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        if raw._unfired[nr, nc] > 0.5 and raw._sonar_scanned[nr, nc] < 0.5:
                            score += 1
            if score > best_score:
                best_score = score
                best_center = (r, c)
    return best_center


def sonar_constrained_occupancy(raw):
    """Compute occupancy map with sonar-zero areas treated as blocked."""
    h, w = raw.board_height, raw.board_width

    # Build an augmented "misses" mask that includes sonar-zero cells
    augmented_misses = raw._misses.copy()

    # If sonar scanned an area and found 0 ships, mark all unfired cells
    # in that diamond as "pseudo-misses" for occupancy computation
    scanned = raw._sonar_scanned > 0.5
    zero_density = raw._sonar_density < 0.001
    sonar_blocked = scanned & zero_density & (raw._unfired > 0.5)
    augmented_misses[sonar_blocked] = 1.0

    return compute_occupancy_map(
        h, w,
        raw.remaining_sizes,
        augmented_misses,
        raw._sunk_cells,
        raw._unfired,
    )


def sonar_expert_v3(env, sonar_used):
    raw = env.unwrapped
    h, w = raw.board_height, raw.board_width
    board_cells = h * w
    unfired = raw._unfired.flatten().astype(bool)

    # Phase 0: Use sonar at start
    if sonar_used < 3 and raw.sonar_remaining > 0:
        center = pick_sonar_center(raw)
        if center:
            cr, cc = center
            return board_cells + cr * w + cc

    # Phase 2: Target mode (unsunk hits)
    unsunk_hits = (raw._hits > 0.5) & (raw._sunk_cells < 0.5)
    if unsunk_hits.any():
        candidate_scores = np.zeros(h * w, dtype=np.float32)
        hit_rows, hit_cols = np.where(unsunk_hits)
        hit_set = set(zip(hit_rows.tolist(), hit_cols.tolist()))

        for r, c in zip(hit_rows, hit_cols):
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and unfired[nr * w + nc]:
                    candidate_scores[nr * w + nc] += 1.0
                    opp_r, opp_c = r - dr, c - dc
                    if (opp_r, opp_c) in hit_set:
                        candidate_scores[nr * w + nc] += 3.0

        if candidate_scores.max() > 0:
            return int(np.argmax(candidate_scores))
        # Fallback to sonar-constrained occupancy
        occ = sonar_constrained_occupancy(raw)
        occ_flat = occ.flatten()
        occ_flat[~unfired] = -1.0
        return int(np.argmax(occ_flat))

    # Phase 1: Hunt mode with sonar-constrained occupancy
    occ = sonar_constrained_occupancy(raw)

    # Additional boost for high-density sonar areas
    scanned = raw._sonar_scanned > 0.5
    high_density = scanned & (raw._sonar_density >= 0.001)
    if high_density.any():
        occ[high_density] *= (1.0 + raw._sonar_density[high_density] * 10.0)

    occ_flat = occ.flatten()
    occ_flat[~unfired] = -1.0
    return int(np.argmax(occ_flat))


# ─── Test ────────────────────────────────────────────────────────
shots_list = []
for ep in range(500):
    env = gym.make('BattleshipV2-v0', fire_only=False, enemy_move_prob=0.0, enemy_move_max=0)
    env = ActionMasker(env, _mask_fn)
    obs, info = env.reset(seed=1000+ep)
    done = False
    sonar_used = 0
    while not done:
        action = sonar_expert_v3(env.env, sonar_used)
        if action >= env.env.unwrapped.board_height * env.env.unwrapped.board_width:
            sonar_used += 1
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    shots_list.append(info['total_shots'])
    env.close()

shots = np.array(shots_list)
print(f'Sonar Expert v3 - constrained occupancy (500 eps, no enemy move):')
print(f'  mean={shots.mean():.1f}, median={np.median(shots):.0f}')
print(f'  min={shots.min()}, max={shots.max()}, std={shots.std():.1f}')
print(f'  <100: {(shots < 100).sum()}/500 ({(shots < 100).mean()*100:.0f}%)')
print(f'  <90:  {(shots < 90).sum()}/500 ({(shots < 90).mean()*100:.0f}%)')
print(f'  <80:  {(shots < 80).sum()}/500 ({(shots < 80).mean()*100:.0f}%)')

# With enemy moves
shots_em = []
for ep in range(200):
    env = gym.make('BattleshipV2-v0', fire_only=False, enemy_move_prob=0.02, enemy_move_max=3)
    env = ActionMasker(env, _mask_fn)
    obs, info = env.reset(seed=2000+ep)
    done = False
    sonar_used = 0
    while not done:
        action = sonar_expert_v3(env.env, sonar_used)
        if action >= env.env.unwrapped.board_height * env.env.unwrapped.board_width:
            sonar_used += 1
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    shots_em.append(info['total_shots'])
    env.close()

shots_em = np.array(shots_em)
print(f'\nWith enemy moves (200 eps):')
print(f'  mean={shots_em.mean():.1f}, median={np.median(shots_em):.0f}')
print(f'  min={shots_em.min()}, max={shots_em.max()}')
print(f'  <100: {(shots_em < 100).sum()}/200 ({(shots_em < 100).mean()*100:.0f}%)')
