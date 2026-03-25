"""Test: does sonar-constrained occupancy in env improve the existing model
WITHOUT any retraining?"""
import sys
sys.path.insert(0, '/root/autodl-tmp/BattleShip/rl')
import numpy as np
import gymnasium as gym
import battleship_env
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

def _mask_fn(env):
    return env.unwrapped.action_masks()

BASELINE = "/root/autodl-tmp/autoresearch_v11_03/best_model/best_model"
model = MaskablePPO.load(BASELINE, device="cuda")

# Eval with new sonar-constrained occupancy (200 eps, no enemy move)
shots_list = []
sonars_list = []
for ep in range(200):
    env = gym.make('BattleshipV2-v0', fire_only=False, enemy_move_prob=0.0, enemy_move_max=0)
    env = ActionMasker(env, _mask_fn)
    obs, _ = env.reset(seed=1000+ep)
    done = False
    while not done:
        masks = env.unwrapped.action_masks()
        action, _ = model.predict(obs, deterministic=True, action_masks=masks)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    shots_list.append(info["total_shots"])
    sonars_list.append(info["total_sonars"])
    env.close()

shots = np.array(shots_list)
sonars = np.array(sonars_list)
print(f"Model + sonar-constrained obs (200 eps, static):")
print(f"  mean={shots.mean():.1f}, median={np.median(shots):.0f}")
print(f"  min={shots.min()}, max={shots.max()}, std={shots.std():.1f}")
print(f"  <100: {(shots < 100).sum()}/200 ({(shots < 100).mean()*100:.0f}%)")
print(f"  <110: {(shots < 110).sum()}/200 ({(shots < 110).mean()*100:.0f}%)")
print(f"  sonar: {sonars.mean():.1f}/game")

# Compare: with enemy moves
shots_em = []
for ep in range(200):
    env = gym.make('BattleshipV2-v0', fire_only=False, enemy_move_prob=0.02, enemy_move_max=3)
    env = ActionMasker(env, _mask_fn)
    obs, _ = env.reset(seed=2000+ep)
    done = False
    while not done:
        masks = env.unwrapped.action_masks()
        action, _ = model.predict(obs, deterministic=True, action_masks=masks)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    shots_em.append(info["total_shots"])
    env.close()

shots_em = np.array(shots_em)
print(f"\nWith enemy moves (200 eps):")
print(f"  mean={shots_em.mean():.1f}, median={np.median(shots_em):.0f}")
print(f"  <100: {(shots_em < 100).sum()}/200 ({(shots_em < 100).mean()*100:.0f}%)")
print(f"  <110: {(shots_em < 110).sum()}/200 ({(shots_em < 110).mean()*100:.0f}%)")
