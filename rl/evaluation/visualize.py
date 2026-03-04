import os
import glob

import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
import battleship_env  # noqa: F401
from sb3_contrib.common.wrappers import ActionMasker
from tensorboard.backend.event_processing import event_accumulator

def plot_board_state(obs: np.ndarray, title: str = "Board State") -> plt.Figure:

    h, w = obs.shape[1], obs.shape[2]

    board = np.ones((h, w, 3), dtype=np.float32)  # default white

    for r in range(h):
        for c in range(w):
            if obs[3, r, c] > 0.5:       # sunk (highest priority)
                board[r, c] = [0.3, 0.3, 0.3]
            elif obs[0, r, c] > 0.5:      # hit
                board[r, c] = [1.0, 0.2, 0.2]
            elif obs[1, r, c] > 0.5:      # miss
                board[r, c] = [0.6, 0.7, 1.0]
            elif obs[6, r, c] > 0.5:      # sonar_ships (yellow)
                board[r, c] = [1.0, 1.0, 0.4]
            elif obs[5, r, c] > 0.5:      # sonar_empty (green)
                board[r, c] = [0.6, 1.0, 0.6]

    fig, ax = plt.subplots(1, 1, figsize=(5, 10))
    ax.imshow(board, aspect="equal", interpolation="nearest")

    # Grid lines
    for r in range(h + 1):
        ax.axhline(y=r - 0.5, color="gray", linewidth=0.3, alpha=0.5)
    for c in range(w + 1):
        ax.axvline(x=c - 0.5, color="gray", linewidth=0.3, alpha=0.5)

    # Labels
    ax.set_xticks(range(w))
    ax.set_xticklabels(range(w))
    ax.set_yticks(range(h))
    ax.set_yticklabels([chr(ord("A") + i) for i in range(h)])
    ax.set_title(title, fontsize=13, fontweight="bold")

    plt.tight_layout()
    return fig


def plot_training_curves(log_dir: str) -> plt.Figure:

    event_files = glob.glob(f"{log_dir}/**/events.out.*", recursive=True)
    if not event_files:
        print(f"No TensorBoard log files found in: {log_dir}")
        return None

    ea = event_accumulator.EventAccumulator(
        os.path.dirname(event_files[0]),
        size_guidance={"scalars": 0},
    )
    ea.Reload()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Reward curve
    reward_key = "rollout/ep_rew_mean"
    if reward_key in ea.scalars.Keys():
        events = ea.scalars.Items(reward_key)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        axes[0].plot(steps, values, color="steelblue", linewidth=1.5)
        axes[0].set_title("Mean Episode Reward", fontsize=13)
        axes[0].set_xlabel("Training Steps")
        axes[0].set_ylabel("Reward")
        axes[0].grid(True, alpha=0.3)

    # Episode length curve
    len_key = "rollout/ep_len_mean"
    if len_key in ea.scalars.Keys():
        events = ea.scalars.Items(len_key)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        axes[1].plot(steps, values, color="coral", linewidth=1.5)
        axes[1].set_title("Mean Shots per Game (lower is better)", fontsize=13)
        axes[1].set_xlabel("Training Steps")
        axes[1].set_ylabel("Shots")
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def watch_game(model, seed: int = 99, print_steps: bool = False,
               enemy_move_prob: float = 0.02, enemy_move_max: int = 3):

    board_width = 10

    def mask_fn(env):
        return env.unwrapped.action_masks()

    env = gym.make("BattleshipV2-v0", render_mode="ansi",
                   enemy_move_prob=enemy_move_prob, enemy_move_max=enemy_move_max)
    env = ActionMasker(env, mask_fn)
    obs, info = env.reset(seed=seed)

    board_cells = 20 * board_width

    done = False
    step = 0
    while not done:
        action_masks = env.unwrapped.action_masks()
        action, _ = model.predict(obs, deterministic=True, action_masks=action_masks)

        action_int = int(action)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step += 1

        if print_steps:
            if action_int >= board_cells:
                cell = action_int - board_cells
                row = cell // board_width
                col = cell % board_width
                print(f"  Step {step:3d}: SONAR ({chr(65 + row)}{col})")
            else:
                row = action_int // board_width
                col = action_int % board_width
                hit = "HIT!" if obs[0, row, col] > 0.5 else "miss"
                print(f"  Step {step:3d}: fire ({chr(65 + row)}{col}) -> {hit}")

    env.close()
    print(f"\nGame over! Total shots: {info['total_shots']}, "
          f"Sonars used: {info.get('total_sonars', 0)}")
    return obs, info
