"""
Quick test: BC fine-tune the existing 114-shot model to learn sonar behavior.
Freeze CNN feature extractor, only update policy head.
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/BattleShip/rl')
import numpy as np
import gymnasium as gym
import battleship_env
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from training.bc_pretrain import bc_train, collect_batch

def _mask_fn(env):
    return env.unwrapped.action_masks()

BASELINE = "/root/autodl-tmp/autoresearch_v11_03/best_model/best_model"

print("Loading baseline model (114 shots)...")
model = MaskablePPO.load(BASELINE, device="cuda")
print(f"Action space: {model.action_space}")

# Quick eval before BC
print("\nEval BEFORE BC (50 eps)...")
eval_env = gym.make('BattleshipV2-v0', fire_only=False, enemy_move_prob=0.0, enemy_move_max=0)
eval_env = ActionMasker(eval_env, _mask_fn)
shots_before = []
for ep in range(50):
    obs, _ = eval_env.reset(seed=5000+ep)
    done = False
    while not done:
        masks = eval_env.unwrapped.action_masks()
        action, _ = model.predict(obs, deterministic=True, action_masks=masks)
        obs, _, terminated, truncated, info = eval_env.step(action)
        done = terminated or truncated
    shots_before.append(info["total_shots"])
eval_env.close()
print(f"Before BC: mean={np.mean(shots_before):.1f}, median={np.median(shots_before):.0f}")

# Collect BC data with sonar expert
print("\nCollecting 200K expert steps with sonar...")
env = gym.make('BattleshipV2-v0', fire_only=False, enemy_move_prob=0.0, enemy_move_max=0)
env = ActionMasker(env, _mask_fn)
rng = np.random.default_rng(42)

import torch
for rnd in range(10):
    obs_np, acts_np = collect_batch(env, rng, 20000, epsilon=0.10, use_sonar_expert=True)
    obs_t = torch.tensor(obs_np, dtype=torch.float32)
    acts_t = torch.tensor(acts_np, dtype=torch.long)

    sonar_pct = (acts_np >= 200).sum() / len(acts_np) * 100
    print(f"Round {rnd+1}/10: {len(obs_np)} steps, sonar={sonar_pct:.1f}%")

    model = bc_train(
        model, obs_t, acts_t,
        n_epochs=3,
        batch_size=1024,
        lr=5e-5,  # lower LR for fine-tuning
        device="cuda",
        freeze_shared_extractor=True,  # KEY: keep CNN frozen
        verbose=True,
    )
    del obs_np, acts_np, obs_t, acts_t

env.close()

# Quick eval AFTER BC
print("\nEval AFTER BC (50 eps)...")
eval_env = gym.make('BattleshipV2-v0', fire_only=False, enemy_move_prob=0.0, enemy_move_max=0)
eval_env = ActionMasker(eval_env, _mask_fn)
shots_after = []
sonars_after = []
for ep in range(50):
    obs, _ = eval_env.reset(seed=5000+ep)
    done = False
    while not done:
        masks = eval_env.unwrapped.action_masks()
        action, _ = model.predict(obs, deterministic=True, action_masks=masks)
        obs, _, terminated, truncated, info = eval_env.step(action)
        done = terminated or truncated
    shots_after.append(info["total_shots"])
    sonars_after.append(info["total_sonars"])
eval_env.close()

print(f"After BC:  mean={np.mean(shots_after):.1f}, median={np.median(shots_after):.0f}")
print(f"Sonar usage: {np.mean(sonars_after):.1f}/game")
print(f"Change: {np.mean(shots_before):.1f} -> {np.mean(shots_after):.1f} ({np.mean(shots_after)-np.mean(shots_before):+.1f})")

# Save
save_path = "/root/autodl-tmp/autoresearch_v17_bc_ft/bc_finetuned"
import os; os.makedirs(os.path.dirname(save_path), exist_ok=True)
model.save(save_path)
print(f"\nSaved to {save_path}.zip")
