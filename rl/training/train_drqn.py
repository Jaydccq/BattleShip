"""DRQN training script for Battleship (R2D2 without distributed actors).

Combines:
  - Deep Recurrent Q-Network with GRU + dueling heads
  - Prioritized episode replay with burn-in
  - N-step returns + Double DQN
  - Expert data pre-fill from MC solver
  - Mixed expert / self-play batches with decaying expert ratio

Usage:
    python -m training.train_drqn --expert_data_path expert_data_static_1k.npz
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
import gymnasium as gym

# Ensure the rl/ root is on sys.path so imports work from any cwd
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_RL_ROOT = os.path.dirname(_THIS_DIR)
if _RL_ROOT not in sys.path:
    sys.path.insert(0, _RL_ROOT)

import battleship_env  # noqa: F401 -- registers the gym env
from training.drqn_network import DRQN, masked_q_values, select_action_masked
from training.episode_replay import EpisodeReplayBuffer
from training.reward import REWARD_PRESETS


# ======================================================================
# Expert data loading
# ======================================================================

def load_expert_episodes(
    path: str,
    reward_kwargs: dict,
    max_episodes: int = 0,
) -> list[dict]:
    """Load expert data from npz and convert to episode dicts.

    The npz file has flat arrays with a 'game_id' field to identify
    which timestep belongs to which game. We split by game_id and
    reconstruct per-episode dicts.

    Since the npz does not store rewards from the env (the expert was
    assessed offline), we replay each expert episode through a fresh env
    to collect the actual env rewards with the target reward preset.
    """
    print(f"Loading expert data from: {path}")
    data = np.load(path, allow_pickle=False)

    obs_all = data["obs"]                   # (T, 11, 20, 10)
    actions_all = data["expert_action"]     # (T,) int32
    masks_all = data["action_mask"]         # (T, 400) bool
    game_ids = data["game_id"]              # (T,) int32

    unique_games = np.unique(game_ids)
    if max_episodes > 0:
        unique_games = unique_games[:max_episodes]

    print(f"  Total timesteps in file: {len(obs_all):,}")
    print(f"  Unique games: {len(unique_games)}")

    # Replay through env to get accurate rewards and done signals
    env = gym.make(
        "BattleshipV2-v0",
        fire_only=False,
        enemy_move_prob=0.0,
        enemy_move_max=0,
        **reward_kwargs,
    )

    episodes = []
    skipped = 0

    for gid in unique_games:
        step_mask = game_ids == gid
        ep_obs = obs_all[step_mask]         # (T_ep, 11, 20, 10)
        ep_actions = actions_all[step_mask]  # (T_ep,)
        ep_masks = masks_all[step_mask]      # (T_ep, 400)
        ep_len = len(ep_obs)

        # Replay through env to get rewards and dones
        try:
            env_obs, _ = env.reset(seed=int(gid) + 100_000)
        except Exception:
            skipped += 1
            continue

        rewards = np.zeros(ep_len, dtype=np.float32)
        dones = np.zeros(ep_len, dtype=bool)
        replay_obs = [env_obs.astype(np.float32)]

        valid = True
        for t in range(ep_len):
            action = int(ep_actions[t])
            try:
                next_obs, reward, terminated, truncated, info = env.step(action)
            except Exception:
                valid = False
                break
            rewards[t] = reward
            dones[t] = terminated or truncated
            if t < ep_len - 1:
                replay_obs.append(next_obs.astype(np.float32))
            if terminated or truncated:
                # Episode ended early -- truncate
                ep_len = t + 1
                break

        if not valid:
            skipped += 1
            continue

        # Use the replayed observations (more accurate than stored ones
        # since the env seed may not match exactly), falling back to stored
        # obs if replay was shorter
        replay_obs_arr = np.stack(replay_obs[:ep_len], axis=0)

        episode = {
            "obs": replay_obs_arr[:ep_len],
            "actions": ep_actions[:ep_len].astype(np.int64),
            "rewards": rewards[:ep_len],
            "masks": ep_masks[:ep_len],
            "dones": dones[:ep_len],
            "source": "expert",
        }
        episodes.append(episode)

    env.close()

    print(f"  Loaded {len(episodes)} expert episodes (skipped {skipped})")
    if episodes:
        lens = [len(ep["obs"]) for ep in episodes]
        print(f"  Episode lengths: mean={np.mean(lens):.1f}, "
              f"min={np.min(lens)}, max={np.max(lens)}")

    return episodes


# ======================================================================
# Self-play episode collection
# ======================================================================

def collect_episode(
    env: gym.Env,
    net: DRQN,
    epsilon: float,
    device: torch.device,
) -> tuple[dict, dict]:
    """Collect one episode using epsilon-greedy policy with the DRQN.

    Maintains GRU hidden state across steps within the episode.
    Returns (episode_dict, env_info).
    """
    obs, info = env.reset()
    hidden = net.get_initial_hidden(1, device=device)

    obs_list = []
    action_list = []
    reward_list = []
    mask_list = []
    done_list = []

    done = False
    while not done:
        action_mask = env.unwrapped.action_masks()  # (400,) bool

        # Prepare observation tensor: (1, 1, C, H, W)
        obs_t = torch.from_numpy(obs).float().unsqueeze(0).unsqueeze(0).to(device)
        mask_t = torch.from_numpy(action_mask).bool().unsqueeze(0).to(device)

        with torch.no_grad():
            q_values, hidden = net(obs_t, hidden)  # q: (1, 1, 400)
            q = q_values[:, -1, :]  # (1, 400)

        # Epsilon-greedy with masking
        if np.random.random() < epsilon:
            # Random among legal actions
            legal = np.where(action_mask)[0]
            action = int(np.random.choice(legal))
        else:
            # Greedy among legal actions
            action = int(select_action_masked(q, mask_t).item())

        next_obs, reward, terminated, truncated, info = env.step(action)

        obs_list.append(obs.astype(np.float32))
        action_list.append(action)
        reward_list.append(float(reward))
        mask_list.append(action_mask.copy())
        done_list.append(terminated or truncated)

        obs = next_obs
        done = terminated or truncated

    episode = {
        "obs": np.stack(obs_list, axis=0),
        "actions": np.array(action_list, dtype=np.int64),
        "rewards": np.array(reward_list, dtype=np.float32),
        "masks": np.stack(mask_list, axis=0),
        "dones": np.array(done_list, dtype=bool),
        "source": "self",
    }
    return episode, info


# ======================================================================
# Assessment
# ======================================================================

def assess_policy(
    env: gym.Env,
    net: DRQN,
    device: torch.device,
    n_episodes: int = 50,
    seed_offset: int = 10_000,
) -> dict:
    """Assess DRQN with greedy policy (no epsilon).

    Returns dict with mean_shots, mean_reward, all_shots.
    """
    net.eval()
    all_shots = []
    all_rewards = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed_offset + ep)
        hidden = net.get_initial_hidden(1, device=device)
        done = False
        ep_reward = 0.0

        while not done:
            action_mask = env.unwrapped.action_masks()
            obs_t = torch.from_numpy(obs).float().unsqueeze(0).unsqueeze(0).to(device)
            mask_t = torch.from_numpy(action_mask).bool().unsqueeze(0).to(device)

            with torch.no_grad():
                q_values, hidden = net(obs_t, hidden)
                q = q_values[:, -1, :]
                action = int(select_action_masked(q, mask_t).item())

            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated

        all_shots.append(info["total_shots"])
        all_rewards.append(ep_reward)

    net.train()
    return {
        "mean_shots": float(np.mean(all_shots)),
        "mean_reward": float(np.mean(all_rewards)),
        "std_shots": float(np.std(all_shots)),
        "all_shots": all_shots,
    }


# ======================================================================
# Main training loop
# ======================================================================

def train_drqn(
    n_steps: int = 2_000_000,
    batch_size: int = 32,
    sequence_length: int = 40,
    burn_in_length: int = 10,
    n_step: int = 5,
    gamma: float = 0.997,
    lr: float = 1e-4,
    target_update_freq: int = 2500,
    replay_size: int = 5000,
    min_replay: int = 200,
    expert_data_path: str = "",
    expert_ratio: float = 0.5,
    expert_ratio_final: float = 0.1,
    expert_ratio_decay_steps: int = 500_000,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.01,
    epsilon_decay_steps: int = 500_000,
    eval_freq: int = 10_000,
    n_eval_episodes: int = 50,
    save_dir: str = "drqn_models",
    device: str = "auto",
    reward_preset: str = "converge",
    collect_episodes_per_step: int = 1,
    train_steps_per_collect: int = 4,
    seed: int = 42,
    **kwargs,
) -> None:
    """Train a DRQN agent on the Battleship environment.

    This is an R2D2-style algorithm without distributed actors:
      1. Pre-fill replay buffer with expert episodes (MC solver)
      2. Alternate between:
         a. Collecting self-play episodes (epsilon-greedy)
         b. Training on mixed batches (expert + self-play)
      3. Use burn-in for GRU, n-step returns, Double DQN, prioritized replay
    """
    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    print(f"Device: {dev}")

    os.makedirs(save_dir, exist_ok=True)

    reward_kwargs = REWARD_PRESETS.get(reward_preset, REWARD_PRESETS["converge"])
    print(f"Reward preset: {reward_preset}")
    print(f"Reward kwargs: {reward_kwargs}")

    # Environment for self-play collection
    env = gym.make(
        "BattleshipV2-v0",
        fire_only=False,
        enemy_move_prob=0.0,
        enemy_move_max=0,
        **reward_kwargs,
    )

    # Environment for assessment
    assess_env = gym.make(
        "BattleshipV2-v0",
        fire_only=False,
        enemy_move_prob=0.0,
        enemy_move_max=0,
        **reward_kwargs,
    )

    # Networks
    online_net = DRQN(
        n_channels=11, board_h=20, board_w=10,
        features_dim=256, hidden_dim=256, n_actions=400,
    ).to(dev)

    # Load pre-trained weights if provided
    init_checkpoint = kwargs.get("init_checkpoint", "")
    if init_checkpoint and os.path.exists(init_checkpoint):
        ckpt = torch.load(init_checkpoint, map_location=dev, weights_only=True)
        online_net.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded DRQN weights from {init_checkpoint} (source: {ckpt.get('source', 'unknown')})")

    target_net = copy.deepcopy(online_net)
    target_net.eval()
    for p in target_net.parameters():
        p.requires_grad = False

    optimizer = torch.optim.Adam(online_net.parameters(), lr=lr, eps=1e-5)

    # Replay buffer
    buffer = EpisodeReplayBuffer(
        max_episodes=replay_size,
        sequence_length=sequence_length,
        burn_in_length=burn_in_length,
    )

    # ------------------------------------------------------------------
    # Pre-fill with expert data
    # ------------------------------------------------------------------
    if expert_data_path and os.path.exists(expert_data_path):
        expert_episodes = load_expert_episodes(
            expert_data_path,
            reward_kwargs=reward_kwargs,
        )
        for ep in expert_episodes:
            # High initial priority for expert episodes
            buffer.add_episode(ep, priority=10.0)
        print(f"Buffer pre-filled with {len(expert_episodes)} expert episodes")
    else:
        if expert_data_path:
            print(f"WARNING: Expert data not found at {expert_data_path}")
        print("Starting with empty buffer -- collecting self-play only")

    # ------------------------------------------------------------------
    # Collect initial self-play episodes to reach min_replay
    # ------------------------------------------------------------------
    print(f"Collecting initial episodes to reach min_replay={min_replay}...")
    initial_eps = 0
    while buffer.size < min_replay:
        ep, info = collect_episode(env, online_net, epsilon=1.0, device=dev)
        buffer.add_episode(ep, priority=1.0)
        initial_eps += 1
        if initial_eps % 50 == 0:
            print(f"  Collected {initial_eps} initial episodes "
                  f"(buffer: {buffer.size})")

    print(f"Initial collection done: {initial_eps} self-play episodes")
    print(f"Buffer size: {buffer.size} episodes, ~{buffer.total_steps:,} steps")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    best_mean_shots = float("inf")
    train_step = 0
    ep_collected = 0

    # Rolling stats
    recent_ep_rewards = deque(maxlen=100)
    recent_ep_shots = deque(maxlen=100)
    recent_losses = deque(maxlen=100)

    print("\n" + "=" * 70)
    print("Starting DRQN training")
    print(f"  n_steps={n_steps}, batch_size={batch_size}, "
          f"seq_len={sequence_length}, burn_in={burn_in_length}")
    print(f"  n_step={n_step}, gamma={gamma}, lr={lr}")
    print(f"  target_update_freq={target_update_freq}")
    print(f"  epsilon: {epsilon_start} -> {epsilon_end} over {epsilon_decay_steps} steps")
    print(f"  expert_ratio: {expert_ratio} -> {expert_ratio_final} "
          f"over {expert_ratio_decay_steps} steps")
    print("=" * 70 + "\n")

    t_start = time.time()

    while train_step < n_steps:
        # ----------------------------------------------------------
        # 1. Collect self-play episodes
        # ----------------------------------------------------------
        epsilon = max(
            epsilon_end,
            epsilon_start
            + (epsilon_end - epsilon_start)
            * min(train_step / max(epsilon_decay_steps, 1), 1.0),
        )

        for _ in range(collect_episodes_per_step):
            ep, info = collect_episode(env, online_net, epsilon=epsilon, device=dev)
            ep_reward = float(ep["rewards"].sum())
            ep_shots = info.get("total_shots", len(ep["obs"]))

            buffer.add_episode(ep, priority=1.0)
            ep_collected += 1
            recent_ep_rewards.append(ep_reward)
            recent_ep_shots.append(ep_shots)

        # ----------------------------------------------------------
        # 2. Training updates
        # ----------------------------------------------------------
        current_expert_ratio = max(
            expert_ratio_final,
            expert_ratio
            + (expert_ratio_final - expert_ratio)
            * min(train_step / max(expert_ratio_decay_steps, 1), 1.0),
        )

        for _ in range(train_steps_per_collect):
            if train_step >= n_steps:
                break

            # Sample mixed batch
            batch = buffer.sample_expert_and_self(
                batch_size=batch_size,
                expert_ratio=current_expert_ratio,
                n_step=n_step,
                gamma=gamma,
            )

            loss, td_errors = _train_step(
                online_net=online_net,
                target_net=target_net,
                batch=batch,
                optimizer=optimizer,
                gamma=gamma,
                n_step=n_step,
                burn_in_length=burn_in_length,
                sequence_length=sequence_length,
                device=dev,
            )

            recent_losses.append(loss)

            # Update priorities
            buffer.update_priorities(batch["indices"], td_errors)

            train_step += 1

            # ----------------------------------------------------------
            # 3. Target network update
            # ----------------------------------------------------------
            if train_step % target_update_freq == 0:
                target_net.load_state_dict(online_net.state_dict())

            # ----------------------------------------------------------
            # 4. Logging
            # ----------------------------------------------------------
            if train_step % 1000 == 0:
                elapsed = time.time() - t_start
                mean_loss = np.mean(recent_losses) if recent_losses else 0
                mean_shots = np.mean(recent_ep_shots) if recent_ep_shots else 0
                mean_rew = np.mean(recent_ep_rewards) if recent_ep_rewards else 0
                print(
                    f"[Step {train_step:>8d}/{n_steps}] "
                    f"loss={mean_loss:.4f}  "
                    f"eps={epsilon:.3f}  "
                    f"expert_r={current_expert_ratio:.2f}  "
                    f"shots={mean_shots:.1f}  "
                    f"reward={mean_rew:.1f}  "
                    f"buf={buffer.size}ep/{buffer.total_steps:,}st  "
                    f"elapsed={elapsed:.0f}s"
                )

            # ----------------------------------------------------------
            # 5. Assessment
            # ----------------------------------------------------------
            if train_step % eval_freq == 0:
                result = assess_policy(
                    assess_env, online_net, dev,
                    n_episodes=n_eval_episodes,
                )
                mean_shots = result["mean_shots"]
                mean_rew = result["mean_reward"]
                std_shots = result["std_shots"]

                print(
                    f"  EVAL ({n_eval_episodes} eps): "
                    f"shots={mean_shots:.1f} +/- {std_shots:.1f}  "
                    f"reward={mean_rew:.1f}"
                )

                # Save best model
                if mean_shots < best_mean_shots:
                    best_mean_shots = mean_shots
                    best_path = os.path.join(save_dir, "best_model.pt")
                    torch.save({
                        "model_state_dict": online_net.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "train_step": train_step,
                        "best_mean_shots": best_mean_shots,
                        "result": result,
                    }, best_path)
                    print(f"  NEW BEST! shots={mean_shots:.1f} -> saved to {best_path}")

                # Save periodic checkpoint
                ckpt_path = os.path.join(save_dir, f"checkpoint_{train_step}.pt")
                torch.save({
                    "model_state_dict": online_net.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_step": train_step,
                    "best_mean_shots": best_mean_shots,
                }, ckpt_path)

    # ------------------------------------------------------------------
    # Save final model
    # ------------------------------------------------------------------
    final_path = os.path.join(save_dir, "final_model.pt")
    torch.save({
        "model_state_dict": online_net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_step": train_step,
        "best_mean_shots": best_mean_shots,
    }, final_path)

    elapsed = time.time() - t_start
    print("\n" + "=" * 70)
    print("Training complete!")
    print(f"  Total train steps: {train_step:,}")
    print(f"  Episodes collected: {ep_collected:,}")
    print(f"  Best assessment shots: {best_mean_shots:.1f}")
    print(f"  Elapsed: {elapsed:.1f}s")
    print(f"  Final model: {final_path}")
    print(f"  Best model: {os.path.join(save_dir, 'best_model.pt')}")
    print("=" * 70)

    env.close()
    assess_env.close()


# ======================================================================
# Single training step
# ======================================================================

def _train_step(
    online_net: DRQN,
    target_net: DRQN,
    batch: dict,
    optimizer: torch.optim.Optimizer,
    gamma: float,
    n_step: int,
    burn_in_length: int,
    sequence_length: int,
    device: torch.device,
) -> tuple[float, np.ndarray]:
    """Execute one training step: compute loss, backprop, update.

    Returns (loss_value, td_errors_numpy) where td_errors has shape
    (batch, seq_len).
    """
    online_net.train()

    # Move batch to device
    obs = torch.from_numpy(batch["obs"]).float().to(device)          # (B, total, C, H, W)
    actions = torch.from_numpy(batch["actions"]).long().to(device)    # (B, total)
    rewards_nstep = torch.from_numpy(batch["rewards_nstep"]).float().to(device)  # (B, seq)
    next_obs = torch.from_numpy(batch["next_obs"]).float().to(device)  # (B, seq, C, H, W)
    next_masks = torch.from_numpy(batch["next_masks"]).bool().to(device)  # (B, seq, 400)
    dones_nstep = torch.from_numpy(batch["dones_nstep"]).bool().to(device)  # (B, seq)
    weights = torch.from_numpy(batch["weights"]).float().to(device)   # (B,)
    valid_mask = torch.from_numpy(batch["valid_mask"]).bool().to(device)  # (B, seq)

    batch_size = obs.shape[0]

    # ------------------------------------------------------------------
    # Phase 1: Burn-in (no gradient)
    # Process the burn-in prefix to warm up the GRU hidden state
    # ------------------------------------------------------------------
    hidden = online_net.get_initial_hidden(batch_size, device=device)

    if burn_in_length > 0:
        burn_obs = obs[:, :burn_in_length]  # (B, burn_in, C, H, W)
        with torch.no_grad():
            _, hidden = online_net(burn_obs, hidden)

    # Also get target hidden state from burn-in
    target_hidden = target_net.get_initial_hidden(batch_size, device=device)
    if burn_in_length > 0:
        with torch.no_grad():
            _, target_hidden = target_net(burn_obs, target_hidden)

    # ------------------------------------------------------------------
    # Phase 2: Forward pass on training window (with gradient)
    # ------------------------------------------------------------------
    train_obs = obs[:, burn_in_length:]  # (B, seq_len, C, H, W)
    train_actions = actions[:, burn_in_length:]  # (B, seq_len)

    # Online network Q-values for the training window
    q_values, _ = online_net(train_obs, hidden)  # (B, seq_len, 400)

    # Gather Q-values for actions actually taken
    q_taken = q_values.gather(
        2, train_actions.unsqueeze(-1)
    ).squeeze(-1)  # (B, seq_len)

    # ------------------------------------------------------------------
    # Phase 3: Compute n-step TD targets using Double DQN
    # ------------------------------------------------------------------
    with torch.no_grad():
        # For Double DQN: online net selects actions, target net scores them

        # Online net Q-values for next states (action selection)
        # next_obs: (B, seq_len, C, H, W) -- reshape for single-step forward
        next_obs_flat = next_obs.reshape(
            batch_size * sequence_length, 1, *next_obs.shape[2:]
        )

        # We use zero-init hidden states for next-state scoring.
        # In full R2D2 the stored hidden states would be used; this is a
        # practical simplification that works because Q-targets are
        # bootstrapped from single-step greedy anyway.
        next_hidden_online = online_net.get_initial_hidden(
            batch_size * sequence_length, device=device
        )
        next_q_online, _ = online_net(next_obs_flat, next_hidden_online)
        next_q_online = next_q_online.squeeze(1)  # (B*seq, 400)
        next_q_online = next_q_online.reshape(batch_size, sequence_length, -1)

        # Mask and select best actions
        next_q_masked = masked_q_values(next_q_online, next_masks)
        best_actions = next_q_masked.argmax(dim=-1)  # (B, seq)

        # Target net Q-values for next states (scoring)
        next_hidden_target = target_net.get_initial_hidden(
            batch_size * sequence_length, device=device
        )
        next_q_target, _ = target_net(next_obs_flat, next_hidden_target)
        next_q_target = next_q_target.squeeze(1).reshape(
            batch_size, sequence_length, -1
        )

        # Double DQN: Q_target(s', argmax_a Q_online(s', a))
        next_q_selected = next_q_target.gather(
            2, best_actions.unsqueeze(-1)
        ).squeeze(-1)  # (B, seq)

        # N-step TD target: R_nstep + gamma^n * Q(s_{t+n}, a*) * (1 - done)
        gamma_n = gamma ** n_step
        targets = rewards_nstep + gamma_n * next_q_selected * (~dones_nstep).float()

    # ------------------------------------------------------------------
    # Phase 4: Compute loss and backprop
    # ------------------------------------------------------------------
    # TD error
    td_error = q_taken - targets  # (B, seq)

    # Huber loss (smooth L1), masked by valid positions
    element_loss = F.smooth_l1_loss(q_taken, targets, reduction="none")  # (B, seq)
    element_loss = element_loss * valid_mask.float()  # zero out padded positions

    # Weight by IS weights
    # weights: (B,) -> (B, 1) for broadcasting
    weighted_loss = element_loss * weights.unsqueeze(1)

    # Mean over valid positions
    n_valid = valid_mask.float().sum().clamp(min=1.0)
    loss = weighted_loss.sum() / n_valid

    optimizer.zero_grad()
    loss.backward()

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(online_net.parameters(), max_norm=10.0)

    optimizer.step()

    # Return TD errors for priority update (detached, on CPU)
    td_errors_np = td_error.abs().detach().cpu().numpy()  # (B, seq)

    return float(loss.item()), td_errors_np


# ======================================================================
# CLI
# ======================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train DRQN (R2D2-style) on Battleship"
    )

    # Core training
    p.add_argument("--n_steps", type=int, default=2_000_000,
                    help="Total training update steps")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--sequence_length", type=int, default=40,
                    help="Training window length per subsequence")
    p.add_argument("--burn_in_length", type=int, default=10,
                    help="GRU burn-in prefix length (no gradient)")
    p.add_argument("--n_step", type=int, default=5,
                    help="N-step return horizon")
    p.add_argument("--gamma", type=float, default=0.997,
                    help="Discount factor")
    p.add_argument("--lr", type=float, default=1e-4,
                    help="Adam learning rate")
    p.add_argument("--target_update_freq", type=int, default=2500,
                    help="Steps between target network syncs")

    # Replay buffer
    p.add_argument("--replay_size", type=int, default=5000,
                    help="Maximum episodes in replay buffer")
    p.add_argument("--min_replay", type=int, default=200,
                    help="Min episodes before training starts")

    # Expert data
    p.add_argument("--expert_data_path", type=str, default="",
                    help="Path to MC solver expert data (.npz)")
    p.add_argument("--expert_ratio", type=float, default=0.5,
                    help="Initial fraction of expert data in each batch")
    p.add_argument("--expert_ratio_final", type=float, default=0.1,
                    help="Final expert ratio after decay")
    p.add_argument("--expert_ratio_decay_steps", type=int, default=500_000,
                    help="Steps to decay expert ratio")

    # Exploration
    p.add_argument("--epsilon_start", type=float, default=1.0)
    p.add_argument("--epsilon_end", type=float, default=0.01)
    p.add_argument("--epsilon_decay_steps", type=int, default=500_000)

    # Assessment
    p.add_argument("--eval_freq", type=int, default=10_000,
                    help="Steps between assessments")
    p.add_argument("--n_eval_episodes", type=int, default=50)

    # Collection / training ratio
    p.add_argument("--collect_episodes_per_step", type=int, default=1,
                    help="Self-play episodes to collect per outer loop iteration")
    p.add_argument("--train_steps_per_collect", type=int, default=4,
                    help="Training updates per collection round")

    # Saving
    p.add_argument("--save_dir", type=str, default="drqn_models")
    p.add_argument("--device", type=str, default="auto",
                    choices=["auto", "cpu", "cuda"])

    # Environment
    p.add_argument("--reward_preset", type=str, default="converge",
                    choices=list(REWARD_PRESETS.keys()),
                    help="Reward shaping preset")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init_checkpoint", type=str, default="",
                    help="Path to pre-initialized DRQN checkpoint (e.g. from DAgger transfer)")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_drqn(**vars(args))
