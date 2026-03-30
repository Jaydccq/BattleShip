"""Upgrade an 11-channel MaskablePPO model to 15-channel obs space.

Copies weights for the first 11 input channels, initializes the 4 new
sonar-type channels with small random weights.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import gymnasium as gym
import battleship_env
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from training.train import BattleshipCNN


def _mask_fn(env):
    return env.unwrapped.action_masks()


def upgrade_model(old_path, new_path, device="auto"):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading old 11-channel model from {old_path}...")
    old_model = MaskablePPO.load(old_path, device=device)
    old_policy = old_model.policy

    # Create new 15-channel environment + model
    print("Creating new 15-channel model...")
    env = gym.make('BattleshipV2-v0', fire_only=False,
                    enemy_move_prob=0.0, enemy_move_max=0, legacy_obs=False)
    env = ActionMasker(env, _mask_fn)
    vec_env = VecMonitor(DummyVecEnv([lambda: env]))

    policy_kwargs = {
        "features_extractor_class": BattleshipCNN,
        "features_extractor_kwargs": {"features_dim": 256},
        "normalize_images": False,
        "net_arch": dict(pi=[128, 64], vf=[128, 64]),
    }
    new_model = MaskablePPO(
        "CnnPolicy", vec_env,
        policy_kwargs=policy_kwargs,
        device=device, verbose=0,
    )
    new_policy = new_model.policy

    # Transfer weights
    old_sd = old_policy.state_dict()
    new_sd = new_policy.state_dict()

    transferred = 0
    for key in new_sd:
        if key in old_sd:
            old_shape = old_sd[key].shape
            new_shape = new_sd[key].shape

            if old_shape == new_shape:
                # Same shape: direct copy
                new_sd[key] = old_sd[key].clone()
                transferred += 1
            elif key == "features_extractor.conv.0.weight":
                # First conv layer: (32, 11, 3, 3) → (32, 15, 3, 3)
                # Copy first 11 input channels, init new 4 with small random
                print(f"  {key}: {old_shape} → {new_shape}")
                new_sd[key][:, :11, :, :] = old_sd[key].clone()
                # Initialize new channels with small values (Xavier-like)
                fan_in = 15 * 3 * 3
                std = (2.0 / fan_in) ** 0.5
                new_sd[key][:, 11:, :, :] = torch.randn_like(new_sd[key][:, 11:, :, :]) * std * 0.1
                transferred += 1
                print(f"    Copied 11ch, initialized 4 new ch (std={std*0.1:.4f})")
            else:
                print(f"  SKIP {key}: shape mismatch {old_shape} vs {new_shape}")

    new_policy.load_state_dict(new_sd)
    print(f"Transferred {transferred}/{len(new_sd)} parameter tensors")

    # Save
    os.makedirs(os.path.dirname(new_path) if os.path.dirname(new_path) else ".", exist_ok=True)
    new_model.save(new_path)
    print(f"Saved to {new_path}.zip")

    # Quick verify
    obs, _ = env.reset()
    print(f"Obs shape: {obs.shape}")
    masks = env.unwrapped.action_masks()
    action, _ = new_model.predict(obs, deterministic=True, action_masks=masks)
    print(f"Test predict: action={action}")
    print("Upgrade complete!")

    vec_env.close()
    return new_model


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--old_path", default="/root/autodl-tmp/dagger_finetune/dagger_best")
    p.add_argument("--new_path", default="/root/autodl-tmp/dagger_15ch/model_15ch")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    upgrade_model(args.old_path, args.new_path, args.device)
