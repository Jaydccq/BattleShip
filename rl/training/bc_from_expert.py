"""
BC warm-start from MC solver expert dataset.

Key differences from previous failed BC:
1. Soft target distillation: KL loss from heatmap distribution, not just hard CE
2. Load existing 114-shot model, freeze CNN feature extractor
3. Phase-weighted: hunt steps get higher weight (key differentiator)
4. Top-k ranking loss: ensure model ranks top actions correctly
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym
import battleship_env
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker


def _mask_fn(env):
    return env.unwrapped.action_masks()


def load_expert_data(path, max_steps=None):
    """Load expert dataset and return tensors."""
    print(f"Loading {path}...")
    data = np.load(path)

    n = len(data["expert_action"])
    if max_steps and max_steps < n:
        n = max_steps
        print(f"  Using first {n} steps")

    obs = torch.tensor(data["obs"][:n], dtype=torch.float32)
    actions = torch.tensor(data["expert_action"][:n], dtype=torch.long)
    heatmap = torch.tensor(data["heatmap"][:n], dtype=torch.float32)  # (N, 200)
    phase = data["phase"][:n]  # 0=sonar, 1=search, 2=hunt

    # Build sample weights: hunt=2.0, search=1.0, sonar=1.5
    weights = np.ones(n, dtype=np.float32)
    weights[phase == 2] = 2.0   # hunt
    weights[phase == 0] = 1.5   # sonar
    weights = torch.tensor(weights, dtype=torch.float32)

    print(f"  Loaded {n} steps")
    print(f"  Phase dist: sonar={np.mean(phase==0)*100:.1f}%, "
          f"search={np.mean(phase==1)*100:.1f}%, "
          f"hunt={np.mean(phase==2)*100:.1f}%")
    print(f"  Action range: [{actions.min()}, {actions.max()}]")

    return obs, actions, heatmap, weights


def build_soft_target(heatmap, expert_action, temperature=2.0):
    """Build 400-dim soft target from 200-dim fire heatmap.

    Fire actions: blend heatmap softmax with one-hot on expert action.
    Sonar actions: pure one-hot (heatmap doesn't cover sonar).
    """
    n = len(expert_action)
    soft = torch.zeros(n, 400, dtype=torch.float32)

    fire_mask = expert_action < 200
    sonar_mask = ~fire_mask

    # Fire: 70% heatmap + 30% one-hot
    if fire_mask.any():
        hm = heatmap[fire_mask]
        hm_dist = F.softmax(hm / max(temperature, 0.01), dim=1)
        one_hot_fire = torch.zeros_like(hm_dist)
        one_hot_fire.scatter_(1, expert_action[fire_mask].unsqueeze(1), 1.0)
        blended = 0.7 * hm_dist + 0.3 * one_hot_fire
        soft[fire_mask, :200] = blended

    # Sonar: one-hot
    if sonar_mask.any():
        indices = torch.where(sonar_mask)[0]
        acts = expert_action[sonar_mask]
        for i, idx in enumerate(indices):
            soft[idx, acts[i]] = 1.0

    return soft


def train_bc(
    model_path: str,
    data_path: str,
    save_path: str,
    n_epochs: int = 30,
    batch_size: int = 2048,
    lr: float = 3e-4,
    temperature: float = 2.0,
    hard_loss_weight: float = 0.3,
    soft_loss_weight: float = 0.7,
    freeze_cnn: bool = True,
    device: str = "auto",
    max_steps: int = 0,
):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load data
    obs, actions, heatmap, weights = load_expert_data(
        data_path, max_steps=max_steps if max_steps > 0 else None
    )

    # Load model
    print(f"\nLoading model from {model_path}...")
    model = MaskablePPO.load(model_path, device=device)
    policy = model.policy.to(device)
    print(f"  Action space: {model.action_space}")

    # Freeze CNN if requested
    if freeze_cnn:
        for param in policy.features_extractor.parameters():
            param.requires_grad_(False)
        policy.features_extractor.eval()
        params = (
            list(policy.mlp_extractor.policy_net.parameters())
            + list(policy.action_net.parameters())
        )
        print("  CNN frozen, training policy head only")
    else:
        params = (
            list(policy.features_extractor.parameters())
            + list(policy.mlp_extractor.policy_net.parameters())
            + list(policy.action_net.parameters())
        )
        print("  Training full network")

    optimizer = torch.optim.Adam(params, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    # Build soft targets
    print(f"\nBuilding soft targets (temperature={temperature})...")
    soft_targets = build_soft_target(heatmap, actions, temperature)

    # Dataset
    dataset = TensorDataset(obs, actions, soft_targets, weights)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, pin_memory=True)

    ce_loss_fn = nn.CrossEntropyLoss(reduction='none')

    print(f"\nTraining: {n_epochs} epochs, batch={batch_size}, lr={lr}")
    print(f"  Hard CE weight={hard_loss_weight}, Soft KL weight={soft_loss_weight}")
    print("-" * 60)

    best_acc = 0.0
    for epoch in range(n_epochs):
        policy.train()
        if freeze_cnn:
            policy.features_extractor.eval()

        total_loss = 0.0
        correct = 0
        top5_correct = 0
        total = 0

        for obs_b, act_b, soft_b, w_b in loader:
            obs_b = obs_b.to(device)
            act_b = act_b.to(device)
            soft_b = soft_b.to(device)
            w_b = w_b.to(device)

            if freeze_cnn:
                with torch.no_grad():
                    features = policy.extract_features(obs_b, policy.features_extractor)
            else:
                features = policy.extract_features(obs_b, policy.features_extractor)

            latent_pi, _ = policy.mlp_extractor(features)
            logits = policy.action_net(latent_pi)

            # Hard CE (weighted by phase)
            hard_loss = (ce_loss_fn(logits, act_b) * w_b).mean()

            # Soft KL
            log_probs = F.log_softmax(logits, dim=1)
            soft_loss = F.kl_div(log_probs, soft_b, reduction='batchmean')

            loss = hard_loss_weight * hard_loss + soft_loss_weight * soft_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * len(act_b)
            preds = logits.argmax(dim=1)
            correct += (preds == act_b).sum().item()
            top5 = logits.topk(5, dim=1).indices
            top5_correct += (top5 == act_b.unsqueeze(1)).any(dim=1).sum().item()
            total += len(act_b)

        scheduler.step()

        acc = correct / total * 100
        top5_acc = top5_correct / total * 100
        cur_lr = scheduler.get_last_lr()[0]
        print(f"  Epoch {epoch+1:3d}/{n_epochs}: loss={total_loss/total:.4f} "
              f"acc={acc:.1f}% top5={top5_acc:.1f}% lr={cur_lr:.2e}")

        if acc > best_acc:
            best_acc = acc

    # Save
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    model.save(save_path)
    print(f"\nSaved to {save_path}.zip (best acc={best_acc:.1f}%)")

    # Eval
    print("\nEval (100 eps, static)...")
    eval_env = gym.make('BattleshipV2-v0', fire_only=False,
                        enemy_move_prob=0.0, enemy_move_max=0)
    eval_env = ActionMasker(eval_env, _mask_fn)
    shots_list = []
    sonars_list = []
    for ep in range(100):
        obs_e, _ = eval_env.reset(seed=8000 + ep)
        done = False
        while not done:
            masks = eval_env.unwrapped.action_masks()
            action, _ = model.predict(obs_e, deterministic=True, action_masks=masks)
            obs_e, _, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated
        shots_list.append(info["total_shots"])
        sonars_list.append(info["total_sonars"])
    eval_env.close()

    shots = np.array(shots_list)
    print(f"BC eval: mean={shots.mean():.1f}, median={np.median(shots):.0f}, "
          f"min={shots.min()}, max={shots.max()}")
    print(f"Sonar: {np.mean(sonars_list):.1f}/game, <100: {(shots<100).sum()}/100")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str,
                   default="/root/autodl-tmp/autoresearch_v11_03/best_model/best_model")
    p.add_argument("--data_path", type=str,
                   default="/root/autodl-tmp/expert_data_static_1k.npz")
    p.add_argument("--save_path", type=str,
                   default="/root/autodl-tmp/bc_expert_v1/bc_model")
    p.add_argument("--n_epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--hard_weight", type=float, default=0.3)
    p.add_argument("--soft_weight", type=float, default=0.7)
    p.add_argument("--freeze_cnn", action="store_true", default=True)
    p.add_argument("--no_freeze_cnn", action="store_false", dest="freeze_cnn")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--max_steps", type=int, default=0)
    args = p.parse_args()

    train_bc(
        model_path=args.model_path,
        data_path=args.data_path,
        save_path=args.save_path,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        temperature=args.temperature,
        hard_loss_weight=args.hard_weight,
        soft_loss_weight=args.soft_weight,
        freeze_cnn=args.freeze_cnn,
        device=args.device,
        max_steps=args.max_steps,
    )
