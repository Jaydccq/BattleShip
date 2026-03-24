"""
Behavioral Cloning pre-training for Battleship PPO.

Expert policy: fire using a simple two-phase hunt/target rule.
This teaches the network basic hunt/target behavior before RL fine-tuning.

Usage:
    python -m training.bc_pretrain --help
"""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import gymnasium as gym

import battleship_env  # noqa: F401 — registers BattleshipV2-v0
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from training.policy import BattleshipCNN


def _mask_fn(env):
    return env.unwrapped.action_masks()


def expert_action(env, epsilon=0.0):
    """
    Two-phase expert:
    - Hunt phase (no unsunk hits): fire at argmax(occupancy) — search prior
    - Target phase (unsunk hits exist): fire adjacent to existing hits first
    Never uses sonar, so BC labels are always in [0, board_cells).
    """
    raw = env.unwrapped
    h, w = raw.board_height, raw.board_width
    unfired = raw._unfired.flatten().astype(bool)

    # Check for unsunk hits (target phase)
    unsunk_hits = (raw._hits > 0.5) & (raw._sunk_cells < 0.5)  # (H, W)
    if unsunk_hits.any():
        # Target phase: deterministic — no epsilon, no random corruption.
        candidate_scores = np.zeros(h * w, dtype=np.float32)
        hit_rows, hit_cols = np.where(unsunk_hits)
        for r, c in zip(hit_rows, hit_cols):
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and unfired[nr * w + nc]:
                    candidate_scores[nr * w + nc] += 1.0
        if candidate_scores.max() > 0:
            return int(np.argmax(candidate_scores))
        # No adjacent unfired cells: fallback to occupancy, still no epsilon.
        occupancy = raw._get_occupancy()
        occ_flat = occupancy.flatten()
        occ_flat[~unfired] = -1.0
        return int(np.argmax(occ_flat))

    # Hunt phase only: apply epsilon for state diversity
    if random.random() < epsilon:
        valid = np.where(unfired)[0]
        return int(np.random.choice(valid))

    # Hunt phase: argmax occupancy
    occupancy = raw._get_occupancy()
    occ_flat = occupancy.flatten()
    occ_flat[~unfired] = -1.0
    return int(np.argmax(occ_flat))


def collect_batch(env, rng, n_steps, epsilon, hunt_only=False):
    """Collect exactly n_steps (obs, action) pairs from the environment.

    Args:
        hunt_only: If True, only collect samples from hunt states (no unsunk
            hits). Target-phase steps are still executed to advance the game,
            but are excluded from the training set. This prevents BC from
            overwriting RL-learned target behavior with fire-only labels.
    """
    obs_buf = []
    act_buf = []
    obs, _ = env.reset(seed=int(rng.integers(0, 2**31)))
    done = False
    collected = 0
    while collected < n_steps:
        raw = env.env.unwrapped
        in_hunt = not (raw._hits > 0.5).any()

        action = expert_action(env.env, epsilon=epsilon)

        if not hunt_only or in_hunt:
            obs_buf.append(obs.copy())
            act_buf.append(action)
            collected += 1

        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        if done:
            obs, _ = env.reset(seed=int(rng.integers(0, 2**31)))
            done = False
    return (
        np.array(obs_buf, dtype=np.float32),
        np.array(act_buf, dtype=np.int64),
    )


def build_model(features_dim=256, device="cpu", fire_only=False):
    """Build a fresh MaskablePPO model matching the given action space."""
    env = gym.make(
        "BattleshipV2-v0",
        fire_only=fire_only,
        enemy_move_prob=0.0,
        enemy_move_max=0,
    )
    env = ActionMasker(env, _mask_fn)
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
    vec_env = VecMonitor(DummyVecEnv([lambda: env]))

    policy_kwargs = {
        "features_extractor_class": BattleshipCNN,
        "features_extractor_kwargs": {"features_dim": features_dim},
        "normalize_images": False,
        "net_arch": dict(pi=[128, 64], vf=[128, 64]),
    }
    model = MaskablePPO(
        "CnnPolicy",
        vec_env,
        policy_kwargs=policy_kwargs,
        device=device,
        verbose=0,
    )
    vec_env.close()
    return model


def bc_train(
    model,
    obs_tensor,
    actions_tensor,
    n_epochs=10,
    batch_size=512,
    lr=1e-3,
    device="cpu",
    freeze_shared_extractor=False,
    verbose=True,
):
    """
    Train the policy's action_net via cross-entropy loss on expert actions.
    Only updates the shared CNN features + actor head (not value head).
    """
    policy = model.policy.to(device)
    policy.train()

    # When loading an existing PPO checkpoint, keep the shared extractor fixed
    # so the critic remains calibrated to the saved feature space.
    if freeze_shared_extractor:
        for param in policy.features_extractor.parameters():
            param.requires_grad_(False)
        policy.features_extractor.eval()
        params = (
            list(policy.mlp_extractor.policy_net.parameters())
            + list(policy.action_net.parameters())
        )
        if verbose:
            print("  Freezing shared feature extractor during BC to keep critic aligned")
    else:
        params = (
            list(policy.features_extractor.parameters())
            + list(policy.mlp_extractor.policy_net.parameters())
            + list(policy.action_net.parameters())
        )
    optimizer = optim.Adam(params, lr=lr)
    criterion = nn.CrossEntropyLoss()

    dataset = TensorDataset(obs_tensor, actions_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(n_epochs):
        total_loss = 0.0
        correct = 0
        total = 0

        for obs_batch, act_batch in loader:
            obs_batch = obs_batch.to(device)
            act_batch = act_batch.to(device)

            # Forward pass through policy to get action logits
            # SB3 policy: features -> mlp_extractor -> action_net
            if freeze_shared_extractor:
                with torch.no_grad():
                    features = policy.extract_features(obs_batch, policy.features_extractor)
            else:
                features = policy.extract_features(obs_batch, policy.features_extractor)
            latent_pi, _ = policy.mlp_extractor(features)
            logits = policy.action_net(latent_pi)  # (B, n_actions)

            loss = criterion(logits, act_batch)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * len(act_batch)
            preds = logits.argmax(dim=1)
            correct += (preds == act_batch).sum().item()
            total += len(act_batch)

        avg_loss = total_loss / total
        acc = correct / total * 100
        if verbose:
            print(f"  Epoch {epoch+1:3d}/{n_epochs}: loss={avg_loss:.4f}, acc={acc:.1f}%")

    return model


def pretrain(
    n_rounds: int = 20,
    steps_per_round: int = 50000,
    epsilon: float = 0.15,
    n_epochs: int = 3,
    batch_size: int = 1024,
    lr: float = 1e-4,
    features_dim: int = 256,
    fire_only: bool = True,
    hunt_only: bool = False,
    model_dir: str = "models",
    seed: int = 42,
    device: str = "auto",
    load_model: str = "",
    verbose: bool = True,
):
    """
    Online BC: collect steps_per_round steps, train n_epochs, repeat n_rounds.
    Memory stays bounded at O(steps_per_round) instead of O(total_steps).
    Total expert steps = n_rounds * steps_per_round (default 20 * 50k = 1M).
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Online BC: {n_rounds} rounds × {steps_per_round} steps = "
          f"{n_rounds * steps_per_round:,} total expert steps")

    os.makedirs(model_dir, exist_ok=True)

    # Action space matches Phase4 when load_model is set (fire_only=False)
    collect_fire_only = fire_only and not load_model

    # --- Build or load model ---
    if load_model:
        model_path = load_model if load_model.endswith(".zip") else load_model + ".zip"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        print(f"Loading Phase4 model from {load_model} for BC fine-tuning...")
        model = MaskablePPO.load(load_model, device=device)
        print(f"  Action space: {model.action_space}")
    else:
        print("Building new model for BC pre-training...")
        model = build_model(features_dim=features_dim, device=device,
                            fire_only=fire_only)

    # --- Online BC training ---
    env = gym.make(
        "BattleshipV2-v0",
        fire_only=collect_fire_only,
        enemy_move_prob=0.0,
        enemy_move_max=0,
    )
    env = ActionMasker(env, _mask_fn)
    rng = np.random.default_rng(seed)

    if hunt_only:
        print("Hunt-only BC: target-phase steps are executed but excluded from "
              "training set (C-lite: preserves RL-learned target behavior)")
    print(f"\nStarting online BC: {n_epochs} epochs/round, "
          f"batch_size={batch_size}, lr={lr}")
    print("-" * 50)

    for rnd in range(1, n_rounds + 1):
        obs_np, actions_np = collect_batch(env, rng, steps_per_round, epsilon,
                                           hunt_only=hunt_only)
        obs_tensor = torch.tensor(obs_np, dtype=torch.float32)
        actions_tensor = torch.tensor(actions_np, dtype=torch.long)

        print(f"Round {rnd:2d}/{n_rounds} — collected {len(obs_np)} steps, "
              f"actions [{actions_np.min()}..{actions_np.max()}]")

        model = bc_train(
            model, obs_tensor, actions_tensor,
            n_epochs=n_epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
            freeze_shared_extractor=bool(load_model),
            verbose=verbose,
        )

        # Free memory explicitly
        del obs_np, actions_np, obs_tensor, actions_tensor

    env.close()

    # --- Save ---
    save_path = os.path.join(model_dir, "bc_pretrained")
    model.save(save_path)
    print(f"\nBC model saved to: {save_path}.zip")

    # Quick eval
    print("\nQuick evaluation (100 episodes)...")
    eval_env = gym.make(
        "BattleshipV2-v0",
        fire_only=collect_fire_only,
        enemy_move_prob=0.0,
        enemy_move_max=0,
    )
    eval_env = ActionMasker(eval_env, _mask_fn)
    shots_list = []
    for ep in range(100):
        obs, _ = eval_env.reset(seed=20000 + ep)
        done = False
        while not done:
            masks = eval_env.unwrapped.action_masks()
            action, _ = model.predict(obs, deterministic=True, action_masks=masks)
            obs, _, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated
        shots_list.append(info["total_shots"])
    eval_env.close()

    print(f"BC policy eval: mean_shots={np.mean(shots_list):.1f}, "
          f"median={np.median(shots_list):.0f}, "
          f"min={np.min(shots_list)}, max={np.max(shots_list)}")
    return model


def parse_args():
    p = argparse.ArgumentParser(description="Behavioral Cloning pre-training for Battleship")
    p.add_argument("--n_rounds", type=int, default=20,
                   help="Number of online BC rounds")
    p.add_argument("--steps_per_round", type=int, default=50000,
                   help="Expert steps collected per round (controls memory usage)")
    p.add_argument("--epsilon", type=float, default=0.15,
                   help="Random action probability for hunt state diversity")
    p.add_argument("--n_epochs", type=int, default=3,
                   help="BC training epochs per round")
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--features_dim", type=int, default=256)
    p.add_argument("--fire_only", action="store_true", default=True)
    p.add_argument("--no_fire_only", action="store_false", dest="fire_only")
    p.add_argument("--hunt_only", action="store_true", default=False,
                   help="Only collect BC samples from hunt states (no unsunk hits). "
                        "Target-phase steps advance the game but are not labeled.")
    p.add_argument("--model_dir", type=str, default="models")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--load_model", type=str, default="",
                   help="Load existing PPO model for BC fine-tuning (Method B)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    pretrain(**vars(args))
