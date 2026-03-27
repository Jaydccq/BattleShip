"""Expert dataset collection script for BC warm-start and DAgger training.

Runs MCSolver against BattleshipEnv and stores rich per-timestep records
containing observations, action masks, the solver chosen action, the full
fire-cell heatmap, phase metadata, and game-level statistics.

Usage (CLI):
    python collect_expert_data.py --n_games 1000 --save_path expert_data.npz

Output: compressed .npz file; load via np.load(path, allow_pickle=False).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Path setup -- allow running from any working directory
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_RL_ROOT = os.path.dirname(_THIS_DIR)
if _RL_ROOT not in sys.path:
    sys.path.insert(0, _RL_ROOT)

from battleship_env.env import BattleshipEnv
from agents.mc_solver import MCSolver

# ---------------------------------------------------------------------------
# Phase encoding  (0=sonar, 1=search, 2=hunt)
# ---------------------------------------------------------------------------
_PHASE_SONAR  = 0
_PHASE_SEARCH = 1
_PHASE_HUNT   = 2

_PHASE_MAP   = {"sonar": _PHASE_SONAR, "search": _PHASE_SEARCH, "hunt": _PHASE_HUNT}
_PHASE_NAMES = {v: k for k, v in _PHASE_MAP.items()}


# ---------------------------------------------------------------------------
# Core collection function
# ---------------------------------------------------------------------------

def collect_expert_dataset(
    n_games: int = 1000,
    n_samples: int = 2000,
    save_path: str = "expert_data.npz",
    enemy_move_prob: float = 0.0,
    enemy_move_max: int = 0,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Collect expert trajectories and save to a compressed .npz file.

    Parameters
    ----------
    n_games:         Number of full games to play.
    n_samples:       MC samples per solver heatmap call.
    save_path:       Output file path (.npz).
    enemy_move_prob: Probability of an enemy move per step (0 = deterministic).
    enemy_move_max:  Maximum enemy moves per game.
    seed:            Base random seed; game i uses seed+i.
    verbose:         Print progress and final statistics.

    Returns
    -------
    Dict with the same keys stored in the .npz file.
    """
    env = BattleshipEnv(
        enemy_move_prob=enemy_move_prob,
        enemy_move_max=enemy_move_max,
        fire_only=False,  # action space = 400 (200 fire + 200 sonar)
    )

    board_cells = env.board_height * env.board_width  # 200

    solver = MCSolver(
        board_height=env.board_height,
        board_width=env.board_width,
        n_samples=n_samples,
    )

    # Per-step accumulators (lists -- converted to numpy at the end)
    buf_obs: list[np.ndarray]           = []
    buf_action_mask: list[np.ndarray]   = []
    buf_expert_action: list[int]        = []
    buf_heatmap: list[np.ndarray]       = []
    buf_top_k_actions: list[list[int]]  = []
    buf_top_k_scores: list[list[float]] = []
    buf_phase: list[int]                = []
    buf_has_unsunk_hits: list[bool]     = []
    buf_remaining_ship_count: list[int] = []
    buf_sonar_remaining: list[int]      = []
    buf_total_shots: list[int]          = []
    buf_step_in_game: list[int]         = []
    buf_game_id: list[int]              = []
    buf_game_total_shots: list[int]     = []  # back-filled after game ends

    game_shots_list: list[int] = []
    phase_counts = {_PHASE_SONAR: 0, _PHASE_SEARCH: 0, _PHASE_HUNT: 0}
    t0 = time.time()

    for game_idx in range(n_games):
        obs, info = env.reset(seed=seed + game_idx)
        solver.reset()

        terminated = False
        truncated  = False
        step       = 0
        max_steps  = env._max_steps
        game_start_idx = len(buf_obs)

        while not (terminated or truncated) and step < max_steps:
            action_mask = env.action_masks()  # (400,) bool
            action, solver_info = solver.act_with_info(obs)

            heatmap_full: np.ndarray  = solver_info["heatmap"]
            top_k_actions: list[int]  = solver_info["top_k_actions"]
            top_k_scores: list[float] = solver_info["top_k_scores"]

            # Fire-cell heatmap (first 200 cells), clipped and normalized
            hm = heatmap_full[:board_cells].astype(np.float32)
            hm = np.clip(hm, 0.0, None)
            hm_max = hm.max()
            if hm_max > 0.0:
                hm = hm / hm_max

            # Phase encoding per spec
            if action >= board_cells:
                phase_enc = _PHASE_SONAR
            elif len(solver._unsunk_hit_set) > 0:
                phase_enc = _PHASE_HUNT
            else:
                phase_enc = _PHASE_SEARCH

            has_unsunk_hits      = len(solver._unsunk_hit_set) > 0
            remaining_ship_count = sum(solver._remaining.values())
            sonar_rem            = solver._sonar_remaining

            buf_obs.append(obs.astype(np.float32))
            buf_action_mask.append(action_mask)
            buf_expert_action.append(int(action))
            buf_heatmap.append(hm)
            buf_top_k_actions.append(list(top_k_actions))
            buf_top_k_scores.append(list(top_k_scores))
            buf_phase.append(phase_enc)
            buf_has_unsunk_hits.append(bool(has_unsunk_hits))
            buf_remaining_ship_count.append(int(remaining_ship_count))
            buf_sonar_remaining.append(int(sonar_rem))
            buf_total_shots.append(int(env.total_shots))
            buf_step_in_game.append(int(step))
            buf_game_id.append(int(game_idx))
            buf_game_total_shots.append(-1)  # placeholder

            phase_counts[phase_enc] += 1

            obs_next, reward, terminated, truncated, info = env.step(action)
            solver.update(action, obs_next, reward, info)
            obs  = obs_next
            step += 1

        # Back-fill game_total_shots for every step of this game
        final_shots = int(info.get("total_shots", env.total_shots))
        game_shots_list.append(final_shots)
        for i in range(game_start_idx, len(buf_obs)):
            buf_game_total_shots[i] = final_shots

        if verbose and ((game_idx + 1) % 100 == 0 or game_idx == 0):
            elapsed      = time.time() - t0
            mean_shots   = float(np.mean(game_shots_list))
            steps_so_far = len(buf_obs)
            print(
                f"Game {game_idx + 1:5d}/{n_games}  "
                f"shots={final_shots:3d}  "
                f"avg={mean_shots:6.1f}  "
                f"total_steps={steps_so_far:,}  "
                f"elapsed={elapsed:.1f}s"
            )

    # Convert lists to numpy arrays
    total_steps = len(buf_obs)

    obs_arr              = np.stack(buf_obs, axis=0)                           # (T, 11, 20, 10) float32
    action_mask_arr      = np.stack(buf_action_mask, axis=0)                   # (T, 400) bool
    expert_action_arr    = np.array(buf_expert_action,        dtype=np.int32)  # (T,)
    heatmap_arr          = np.stack(buf_heatmap, axis=0)                       # (T, 200) float32
    top_k_actions_arr    = np.array(buf_top_k_actions,        dtype=np.int16)  # (T, 10)
    top_k_scores_arr     = np.array(buf_top_k_scores,         dtype=np.float32) # (T, 10)
    phase_arr            = np.array(buf_phase,                dtype=np.int8)   # (T,)
    has_unsunk_arr       = np.array(buf_has_unsunk_hits,      dtype=bool)      # (T,)
    remain_count_arr     = np.array(buf_remaining_ship_count, dtype=np.int8)   # (T,)
    sonar_rem_arr        = np.array(buf_sonar_remaining,      dtype=np.int8)   # (T,)
    total_shots_arr      = np.array(buf_total_shots,          dtype=np.int16)  # (T,)
    step_in_game_arr     = np.array(buf_step_in_game,         dtype=np.int16)  # (T,)
    game_id_arr          = np.array(buf_game_id,              dtype=np.int32)  # (T,)
    game_total_shots_arr = np.array(buf_game_total_shots,     dtype=np.int16)  # (T,)

    data = {
        "obs":                  obs_arr,
        "action_mask":          action_mask_arr,
        "expert_action":        expert_action_arr,
        "heatmap":              heatmap_arr,
        "top_k_actions":        top_k_actions_arr,
        "top_k_scores":         top_k_scores_arr,
        "phase":                phase_arr,
        "has_unsunk_hits":      has_unsunk_arr,
        "remaining_ship_count": remain_count_arr,
        "sonar_remaining":      sonar_rem_arr,
        "total_shots":          total_shots_arr,
        "step_in_game":         step_in_game_arr,
        "game_id":              game_id_arr,
        "game_total_shots":     game_total_shots_arr,
    }

    np.savez_compressed(save_path, **data)

    if verbose:
        elapsed_total = time.time() - t0
        shots_arr = np.array(game_shots_list)
        try:
            file_size_mb = os.path.getsize(save_path) / (1024 ** 2)
        except OSError:
            file_size_mb = 0.0

        total_phase_steps = sum(phase_counts.values())
        phase_pct = {
            name: 100.0 * phase_counts[enc] / max(total_phase_steps, 1)
            for name, enc in _PHASE_MAP.items()
        }

        print("\n" + "=" * 65)
        print("Expert dataset collection complete")
        print(f"  Games:          {n_games}")
        print(f"  Total steps:    {total_steps:,}")
        print(f"  Mean shots:     {shots_arr.mean():.1f}")
        print(f"  Median shots:   {float(np.median(shots_arr)):.1f}")
        print(f"  Min / Max:      {shots_arr.min()} / {shots_arr.max()}")
        print(
            f"  Phase dist:     sonar={phase_pct['sonar']:.1f}%  "
            f"search={phase_pct['search']:.1f}%  "
            f"hunt={phase_pct['hunt']:.1f}%"
        )
        print(f"  Saved to:       {os.path.abspath(save_path)}")
        print(f"  File size:      {file_size_mb:.1f} MB")
        print(f"  Elapsed:        {elapsed_total:.1f}s  ({elapsed_total / n_games:.2f}s/game)")
        print("=" * 65)

    return data


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect expert Battleship dataset using MCSolver."
    )
    parser.add_argument("--n_games",         type=int,   default=1000)
    parser.add_argument("--n_samples",       type=int,   default=2000)
    parser.add_argument("--save_path",       type=str,   default="expert_data.npz")
    parser.add_argument("--enemy_move_prob", type=float, default=0.0)
    parser.add_argument("--enemy_move_max",  type=int,   default=0)
    parser.add_argument("--seed",            type=int,   default=42)
    parser.add_argument("--no_verbose",      action="store_true")
    args = parser.parse_args()

    collect_expert_dataset(
        n_games=args.n_games,
        n_samples=args.n_samples,
        save_path=args.save_path,
        enemy_move_prob=args.enemy_move_prob,
        enemy_move_max=args.enemy_move_max,
        seed=args.seed,
        verbose=not args.no_verbose,
    )
