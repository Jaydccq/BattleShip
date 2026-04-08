"""
DAgger (Dataset Aggregation) training for Battleship.

Each round:
1. Current policy plays N games
2. MC solver labels every state the learner visits
3. Only keep states where learner disagrees or has low confidence
4. Aggregate new data into training set
5. Retrain policy on full aggregated dataset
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
from agents.mc_solver import MCSolver


def _mask_fn(env):
    return env.unwrapped.action_masks()


def collect_dagger_round(model, solver, n_games, seed_base, device,
                         disagree_only=True, confidence_threshold=0.3):
    """Run learner, get expert labels, filter by disagreement."""
    obs_buf, act_buf, hm_buf, w_buf = [], [], [], []

    for ep in range(n_games):
        env = gym.make('BattleshipV2-v0', fire_only=False,
                       enemy_move_prob=0.0, enemy_move_max=0)
        env = ActionMasker(env, _mask_fn)
        obs, _ = env.reset(seed=seed_base + ep)
        solver.reset()
        done = False

        while not done:
            masks = env.unwrapped.action_masks()
            with torch.no_grad():
                obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
                policy = model.policy
                features = policy.extract_features(obs_t, policy.features_extractor)
                latent_pi, _ = policy.mlp_extractor(features)
                logits = policy.action_net(latent_pi).squeeze(0)
                mask_t = torch.tensor(masks, dtype=torch.bool).to(device)
                logits[~mask_t] = -1e8
                probs = F.softmax(logits, dim=0)
                learner_action = int(probs.argmax())
                learner_conf = float(probs[learner_action])

            expert_action, expert_info = solver.act_with_info(obs)
            heatmap = np.array(expert_info["heatmap"], dtype=np.float32)
            mx = heatmap.max()
            if mx > 0:
                heatmap /= mx

            keep = True
            if disagree_only:
                keep = (learner_action != expert_action) or (learner_conf < confidence_threshold)

            if keep:
                obs_buf.append(obs.copy())
                act_buf.append(expert_action)
                hm_buf.append(heatmap)
                has_hits = obs[0].max() > 0.5 and not np.all(obs[3][obs[0] > 0.5] > 0.5)
                w_buf.append(2.0 if has_hits else 1.0)

            obs, _, terminated, truncated, info = env.step(learner_action)
            solver.update(learner_action, obs, 0, info)
            done = terminated or truncated
        env.close()

    if not obs_buf:
        return None, None, None, None
    return (np.array(obs_buf, dtype=np.float32),
            np.array(act_buf, dtype=np.int64),
            np.array(hm_buf, dtype=np.float32),
            np.array(w_buf, dtype=np.float32))


def build_soft_target(heatmap, expert_action, temperature=2.0):
    n = len(expert_action)
    soft = np.zeros((n, 400), dtype=np.float32)
    fire_mask = expert_action < 200
    sonar_mask = ~fire_mask
    if fire_mask.any():
        hm = heatmap[fire_mask]
        hm_t = hm / max(temperature, 0.01)
        hm_t = hm_t - hm_t.max(axis=1, keepdims=True)
        exp_hm = np.exp(hm_t)
        hm_dist = exp_hm / exp_hm.sum(axis=1, keepdims=True)
        one_hot = np.zeros_like(hm_dist)
        fire_acts = expert_action[fire_mask]
        one_hot[np.arange(len(fire_acts)), fire_acts] = 1.0
        soft[fire_mask, :200] = 0.7 * hm_dist + 0.3 * one_hot
    if sonar_mask.any():
        indices = np.where(sonar_mask)[0]
        soft[indices, expert_action[sonar_mask]] = 1.0
    return soft


def train_epoch(policy, loader, optimizer, freeze_cnn, device):
    policy.train()
    if freeze_cnn:
        policy.features_extractor.eval()
    ce_fn = nn.CrossEntropyLoss(reduction='none')
    total_loss, correct, total = 0.0, 0, 0
    for obs_b, act_b, soft_b, w_b in loader:
        obs_b, act_b = obs_b.to(device), act_b.to(device)
        soft_b, w_b = soft_b.to(device), w_b.to(device)
        if freeze_cnn:
            with torch.no_grad():
                feat = policy.extract_features(obs_b, policy.features_extractor)
        else:
            feat = policy.extract_features(obs_b, policy.features_extractor)
        lat, _ = policy.mlp_extractor(feat)
        logits = policy.action_net(lat)
        hard = (ce_fn(logits, act_b) * w_b).mean()
        soft_l = F.kl_div(F.log_softmax(logits, dim=1), soft_b, reduction='batchmean')
        loss = 0.3 * hard + 0.7 * soft_l
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        total_loss += loss.item() * len(act_b)
        correct += (logits.argmax(1) == act_b).sum().item()
        total += len(act_b)
    return total_loss / total, correct / total * 100


def run_eval(model, n_games=100, seed_base=9000):
    shots, sonars = [], []
    for ep in range(n_games):
        env = gym.make('BattleshipV2-v0', fire_only=False,
                       enemy_move_prob=0.0, enemy_move_max=0)
        env = ActionMasker(env, _mask_fn)
        obs, _ = env.reset(seed=seed_base + ep)
        done = False
        while not done:
            masks = env.unwrapped.action_masks()
            action, _ = model.predict(obs, deterministic=True, action_masks=masks)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        shots.append(info["total_shots"])
        sonars.append(info["total_sonars"])
        env.close()
    return np.array(shots), np.array(sonars)


def run_dagger(
    model_path, expert_data_path, save_dir,
    n_rounds=10, games_per_round=100, epochs_per_round=5,
    batch_size=2048, lr=1e-4, mc_samples=1000, temperature=2.0,
    confidence_threshold=0.3, freeze_cnn=True, device="auto",
):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(save_dir, exist_ok=True)

    print("Loading initial expert data...")
    init = np.load(expert_data_path)
    all_obs = [init["obs"]]
    all_acts = [init["expert_action"]]
    all_hm = [init["heatmap"]]
    phase = init["phase"]
    iw = np.ones(len(phase), dtype=np.float32)
    iw[phase == 2] = 2.0
    iw[phase == 0] = 1.5
    all_w = [iw]
    print(f"  Initial: {len(all_obs[0])} steps")

    print(f"Loading model from {model_path}...")
    model = MaskablePPO.load(model_path, device=device)
    policy = model.policy.to(device)
    if freeze_cnn:
        for p in policy.features_extractor.parameters():
            p.requires_grad_(False)
    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)
    solver = MCSolver(n_samples=mc_samples)

    shots, _ = run_eval(model, 50, 9000)
    best = shots.mean()
    print(f"[Init] mean={best:.1f}, median={np.median(shots):.0f}, <100={np.sum(shots<100)}/50")
    print("=" * 70)

    for rnd in range(1, n_rounds + 1):
        t0 = time.time()
        print(f"\n--- Round {rnd}/{n_rounds} ---")

        new = collect_dagger_round(
            model, solver, games_per_round, 10000 + rnd * 1000, device,
            disagree_only=True, confidence_threshold=confidence_threshold)

        if new[0] is not None:
            n_before = sum(len(o) for o in all_obs)
            all_obs.append(new[0])
            all_acts.append(new[1])
            all_hm.append(new[2])
            all_w.append(new[3])
            n_after = sum(len(o) for o in all_obs)
            print(f"  +{len(new[0])} disagreement states ({n_before}->{n_after})")
        else:
            n_after = sum(len(o) for o in all_obs)
            print(f"  No disagreements (dataset={n_after})")

        cat_obs = np.concatenate(all_obs)
        cat_acts = np.concatenate(all_acts)
        cat_hm = np.concatenate(all_hm)
        cat_w = np.concatenate(all_w)
        soft = build_soft_target(cat_hm, cat_acts, temperature)

        ds = TensorDataset(
            torch.tensor(cat_obs, dtype=torch.float32),
            torch.tensor(cat_acts, dtype=torch.long),
            torch.tensor(soft, dtype=torch.float32),
            torch.tensor(cat_w, dtype=torch.float32))
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, pin_memory=True)

        for _ in range(epochs_per_round):
            loss, acc = train_epoch(policy, loader, optimizer, freeze_cnn, device)
        print(f"  Train: loss={loss:.4f}, acc={acc:.1f}% ({n_after} steps)")

        # Fixed seed 9000 (same as init) so per-round mean is apple-to-apple
        # across rounds and best-tracking reflects real improvement, not luck.
        shots, sonars = run_eval(model, 50, 9000)
        mean_s = shots.mean()
        print(f"  Eval: mean={mean_s:.1f}, med={np.median(shots):.0f}, "
              f"<100={np.sum(shots<100)}/50, sonar={sonars.mean():.1f}")

        if mean_s < best:
            best = mean_s
            model.save(os.path.join(save_dir, "dagger_best"))
            print(f"  >>> BEST: {mean_s:.1f}")

        print(f"  Time: {time.time()-t0:.0f}s")

    model.save(os.path.join(save_dir, "dagger_final"))
    print("\n" + "=" * 70)
    shots, sonars = run_eval(model, 200, 20000)
    print(f"Final (200 games): mean={shots.mean():.1f}, med={np.median(shots):.0f}, "
          f"min={shots.min()}, max={shots.max()}")
    print(f"<100: {np.sum(shots<100)}/200, sonar={sonars.mean():.1f}")
    print(f"Best during training: {best:.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="/root/autodl-tmp/bc_expert_v1/bc_model")
    p.add_argument("--expert_data_path", default="/root/autodl-tmp/expert_data_static_1k.npz")
    p.add_argument("--save_dir", default="/root/autodl-tmp/dagger_v1")
    p.add_argument("--n_rounds", type=int, default=10)
    p.add_argument("--games_per_round", type=int, default=100)
    p.add_argument("--epochs_per_round", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--mc_samples", type=int, default=1000)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--confidence_threshold", type=float, default=0.3)
    p.add_argument("--freeze_cnn", action="store_true", default=True)
    p.add_argument("--no_freeze_cnn", action="store_false", dest="freeze_cnn")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    run_dagger(**vars(args))
