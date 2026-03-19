import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym

from stable_baselines3.common.vec_env import (
    DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize,
)
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
import battleship_env

from training.callbacks import (
    BattleshipMetricsCallback,
    EntropyCoefficientCallback,
    TimeBudgetCallback,
)
from training.policy import make_cnn_policy_kwargs
from training.reward import REWARD_PRESETS


def linear_schedule(initial_value):
    def func(progress_remaining):
        return progress_remaining * initial_value
    return func


def _resolve_training_device(
    requested_device: str,
    *,
    load_model: str,
    max_wall_time_seconds: float,
    total_timesteps: int,
    n_envs: int,
    n_steps: int,
    batch_size: int,
    n_epochs: int,
) -> tuple[str, str]:
    requested = (requested_device or "auto").lower()

    if requested == "cpu":
        return "cpu", "explicit CPU request"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested explicitly, but torch.cuda.is_available() is False")
        return "cuda", "explicit CUDA request"
    if requested not in {"auto", "smart"}:
        raise ValueError(f"Unsupported device mode: {requested_device}")

    if not torch.cuda.is_available():
        return "cpu", "CUDA is unavailable on this machine"

    rollout_batch = max(1, n_envs * n_steps)
    tiny_scratch_run = (
        not load_model
        and max_wall_time_seconds <= 0
        and total_timesteps <= 200_000
        and rollout_batch <= 256
        and batch_size <= 64
        and n_epochs <= 1
    )
    if tiny_scratch_run:
        return "cpu", "tiny scratch run where CPU avoids GPU launch and transfer overhead"

    wall_clock_optimized_run = bool(load_model) or max_wall_time_seconds > 0
    update_heavy_run = rollout_batch >= 512 or batch_size >= 128 or n_epochs >= 2
    if wall_clock_optimized_run and update_heavy_run:
        return (
            "cuda",
            "time-budgeted or finetuning run where wall-clock policy quality matters more than raw CPU rollout throughput",
        )

    return "cuda", "CUDA is available and the PPO update workload is large enough to benefit from GPU acceleration"


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return nn.functional.relu(self.block(x) + x, inplace=True)


class BattleshipCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        n_channels = observation_space.shape[0]  # 7 channels
        h, w = observation_space.shape[1], observation_space.shape[2]  # 20, 10

        self.conv = nn.Sequential(
            nn.Conv2d(n_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResBlock(32),
            ResBlock(32),
            nn.Conv2d(32, 8, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),  # → 8 * 20 * 10 = 1600
        )
        flat_dim = 8 * h * w  # 1600

        self.fc = nn.Sequential(
            nn.Linear(flat_dim, features_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, observations):
        return self.fc(self.conv(observations))


class MaskedEvalCallback(BaseCallback):

    def __init__(self, eval_env_fn, n_eval_episodes=50, eval_freq=5000,
                 best_model_save_path=None, verbose=0):
        super().__init__(verbose)
        self.eval_env_fn = eval_env_fn
        self.n_eval_episodes = n_eval_episodes
        self.eval_freq = eval_freq
        self.best_model_save_path = best_model_save_path
        self.best_mean_shots = float("inf")
        self.best_mean_reward = None
        self.last_mean_reward = None
        self.last_mean_shots = None
        self._last_eval_timesteps = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval_timesteps < self.eval_freq:
            return True
        self._last_eval_timesteps = self.num_timesteps

        env = self.eval_env_fn()
        episode_rewards = []
        episode_shots = []

        for ep in range(self.n_eval_episodes):
            obs, info = env.reset(seed=10000 + ep)
            done = False
            ep_reward = 0.0
            while not done:
                masks = env.unwrapped.action_masks()
                action, _ = self.model.predict(
                    obs, deterministic=True, action_masks=masks
                )
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                done = terminated or truncated

            episode_rewards.append(ep_reward)
            episode_shots.append(info["total_shots"])

        env.close()

        mean_reward = float(np.mean(episode_rewards))
        mean_shots = float(np.mean(episode_shots))
        self.last_mean_reward = mean_reward
        self.last_mean_shots = mean_shots

        self.logger.record("eval/mean_reward", mean_reward)
        self.logger.record("eval/mean_shots", mean_shots)

        if self.verbose:
            print(f"  Eval ({self.n_eval_episodes} eps): "
                  f"reward={mean_reward:.1f}, shots={mean_shots:.1f}")

        if mean_shots < self.best_mean_shots and self.best_model_save_path:
            self.best_mean_shots = mean_shots
            self.best_mean_reward = mean_reward
            os.makedirs(self.best_model_save_path, exist_ok=True)
            self.model.save(os.path.join(self.best_model_save_path, "best_model"))
            if self.verbose:
                print(f"  New best model! shots={mean_shots:.1f}")

        return True


def _finite_or_none(value):
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return float(value)


def _write_summary(summary_path: str, summary: dict) -> None:
    if not summary_path:
        return
    summary_dir = os.path.dirname(summary_path)
    if summary_dir:
        os.makedirs(summary_dir, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")


def _mask_fn(env: gym.Env) -> np.ndarray:
    return env.unwrapped.action_masks()


def _pretrained_custom_objects() -> dict:
    return {
        "policy_kwargs": make_cnn_policy_kwargs(features_dim=256),
        "observation_space": gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(11, 20, 10),
            dtype=np.float32,
        ),
        "action_space": gym.spaces.Discrete(400),
    }

def make_env(seed, reward_kwargs, env_kwargs=None):
    env_kwargs = env_kwargs or {}
    def _init():
        import battleship_env as _be  # noqa: F811 — register env in subprocess
        env = gym.make("BattleshipV2-v0", **reward_kwargs, **env_kwargs)
        env = ActionMasker(env, _mask_fn)  # SB3-contrib marker
        env.reset(seed=seed)
        return env
    return _init

def train(
    total_timesteps: int = 5_000_000,
    n_envs: int = 8,
    lr: float = 2.5e-4,
    n_steps: int = 512,
    batch_size: int = 256,
    n_epochs: int = 3,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    ent_coef: float = 0.01,
    clip_range: float = 0.15,
    max_grad_norm: float = 0.5,
    vf_coef: float = 0.5,
    eval_freq: int = 50000,
    n_eval_episodes: int = 50,
    save_freq: int = 100000,
    reward_preset: str = "converge",
    seed: int = 42,
    model_dir: str = "models",
    log_dir: str = "logs",
    policy: str = "CnnPolicy",
    progress_bar: bool = False,
    use_subproc: bool = False,

    lr_schedule: str = "constant",
    use_reward_norm: bool = True,
    ent_coef_final: float = 0.001,
    use_trackio: bool = False,
    trackio_project: str = "battleship-rl",
    trackio_space_id: str = "",
    trackio_log_freq: int = 1000,
    push_to_hub: bool = False,
    hub_repo_id: str = "Hanks1234/battleship-ppo",
    enemy_move_prob: float = 0.0,
    enemy_move_max: int = 0,
    fire_only: bool = True,
    load_model: str = "",
    max_wall_time_seconds: float = 0.0,
    summary_path: str = "",
    experiment_tag: str = "",
    device: str = "auto",
) -> MaskablePPO:
    train_started_at = time.monotonic()
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    reward_kwargs = REWARD_PRESETS.get(reward_preset, REWARD_PRESETS["default"])
    env_kwargs = {
        "enemy_move_prob": enemy_move_prob,
        "enemy_move_max": enemy_move_max,
        "fire_only": fire_only,
    }
    print(f"Reward preset: {reward_preset}")
    print(f"Reward parameters: {reward_kwargs}")
    print(f"Enemy move: prob={enemy_move_prob}, max={enemy_move_max}")
    print(f"Fire only: {fire_only}")

    if lr_schedule == "linear":
        learning_rate = linear_schedule(lr)
        print(f"LR schedule: linear decay from {lr} to 0")
    else:
        learning_rate = lr
        print(f"LR schedule: constant {lr}")

    resolved_device, device_reason = _resolve_training_device(
        device,
        load_model=load_model,
        max_wall_time_seconds=max_wall_time_seconds,
        total_timesteps=total_timesteps,
        n_envs=n_envs,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
    )
    print(f"Device request: {device}")
    print(f"Resolved device: {resolved_device}")
    print(f"Device rationale: {device_reason}")
    print("Environment stepping stays on CPU; the selected device only affects PPO policy/value updates.")

    VecEnvCls = SubprocVecEnv if use_subproc else DummyVecEnv
    print(f"Creating {n_envs} environments ({'SubprocVecEnv' if use_subproc else 'DummyVecEnv'})...")
    train_env_fns = [
        make_env(seed=seed + i, reward_kwargs=reward_kwargs, env_kwargs=env_kwargs)
        for i in range(n_envs)
    ]
    vec_env = VecEnvCls(train_env_fns)
    vec_env = VecMonitor(vec_env)

    vec_normalize = None
    if use_reward_norm:
        vec_env = VecNormalize(
            vec_env, norm_obs=False, norm_reward=True, clip_reward=10.0,
        )
        vec_normalize = vec_env
        print("Reward normalization: ON (clip=10.0)")

    def _make_eval_env():
        e = gym.make("BattleshipV2-v0", **reward_kwargs, **env_kwargs)
        e = ActionMasker(e, _mask_fn)
        return e

    policy_kwargs = {}
    if policy == "CnnPolicy":
        policy_kwargs = make_cnn_policy_kwargs(features_dim=256)

    if load_model:
        print(f"Loading pretrained model from: {load_model}")
        model = MaskablePPO(
            policy,
            vec_env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            ent_coef=ent_coef,
            clip_range=clip_range,
            max_grad_norm=max_grad_norm,
            vf_coef=vf_coef,
            verbose=1,
            tensorboard_log=log_dir,
            device=resolved_device,
            seed=seed,
            policy_kwargs=policy_kwargs,
        )
        # Transfer compatible weights from pretrained model
        # Load checkpoint weights on CPU first, then copy into the live model.
        # This is more stable on Windows and avoids wasting GPU memory during init.
        pretrained = MaskablePPO.load(
            load_model,
            device="cpu",
            custom_objects=_pretrained_custom_objects(),
        )
        new_state = model.policy.state_dict()
        pretrained_state = pretrained.policy.state_dict()
        transferred, skipped, partial = 0, 0, 0

        # Channel mapping: old 12-ch obs -> new 11-ch obs
        # Old: 0-4 same, 5=sonar_empty, 6=sonar_ships, 7-11=sub/dest/battle/carrier/occ
        # New: 0-4 same, 5=sonar_density(new), 6-10=sub/dest/battle/carrier/occ
        # Map: old[0:5] -> new[0:5], skip old[5:7], old[7:12] -> new[6:11]
        _OLD_TO_NEW_CH = list(range(5)) + list(range(7, 12))  # [0,1,2,3,4,7,8,9,10,11]

        for key, param in pretrained_state.items():
            if key not in new_state:
                skipped += 1
                print(f"  Skipped (missing): {key}")
                continue
            target = new_state[key]
            if target.shape == param.shape:
                new_state[key] = param
                transferred += 1
            elif (
                key.endswith("conv.0.weight")
                and len(param.shape) == 4
                and param.shape[1] == 12
                and target.shape[1] == 11
            ):
                # First conv layer: remap input channels 12 -> 11
                # Copy 10 matching channels, leave ch5 (sonar_density) random
                for new_ch, old_ch in enumerate(_OLD_TO_NEW_CH):
                    target[:, new_ch] = param[:, old_ch]
                new_state[key] = target
                partial += 1
                print(f"  Channel remap: {key} {param.shape} -> {target.shape} "
                      f"(mapped 10/12 old channels, ch5=new random)")
            elif (
                len(target.shape) == len(param.shape)
                and all(t >= p for t, p in zip(target.shape, param.shape))
            ):
                # Partial copy: pretrained param fits in a slice of the new param
                # e.g. action_net.weight: (200, 64) -> (400, 64)
                slices = tuple(slice(0, p) for p in param.shape)
                new_state[key][slices] = param
                partial += 1
                print(f"  Partial copy: {key} {param.shape} -> {target.shape} "
                      f"(copied {list(param.shape)} into top-left slice)")
            else:
                skipped += 1
                print(f"  Skipped (incompatible): {key} "
                      f"{param.shape} -> {target.shape}")
        model.policy.load_state_dict(new_state)
        print(f"  Transferred {transferred}, partial {partial}, skipped {skipped}")
        del pretrained
        print("Pretrained weights loaded successfully.")
    else:
        print(f"Creating MaskablePPO with policy: {policy}")
        model = MaskablePPO(
            policy,
            vec_env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            ent_coef=ent_coef,
            clip_range=clip_range,
            max_grad_norm=max_grad_norm,
            vf_coef=vf_coef,
            verbose=1,
            tensorboard_log=log_dir,
            device=resolved_device,
            seed=seed,
            policy_kwargs=policy_kwargs,
        )

    # --- Callbacks ---
    eval_callback = MaskedEvalCallback(
        eval_env_fn=_make_eval_env,
        n_eval_episodes=n_eval_episodes,
        eval_freq=max(1, eval_freq),
        best_model_save_path=os.path.join(model_dir, "best_model"),
        verbose=1,
    )
    callbacks = [
        eval_callback,
        CheckpointCallback(
            save_freq=max(save_freq // n_envs, 1),
            save_path=os.path.join(model_dir, "checkpoints"),
            name_prefix="ppo_battleship",
        ),
        BattleshipMetricsCallback(eval_freq=10000, verbose=1),
        EntropyCoefficientCallback(
            ent_coef_initial=ent_coef,
            ent_coef_final=ent_coef_final,
            verbose=1,
        ),
    ]

    time_budget_callback = None
    if max_wall_time_seconds > 0:
        time_budget_callback = TimeBudgetCallback(
            max_seconds=max_wall_time_seconds,
            verbose=1,
        )
        callbacks.append(time_budget_callback)
        print(f"Wall-clock budget: {max_wall_time_seconds:.1f}s")

    if use_trackio:
        try:
            from training.trackio_callback import TrackioCallback
            trackio_cb = TrackioCallback(
                project=trackio_project,
                space_id=trackio_space_id or None,
                log_freq=trackio_log_freq,
                config={
                    "total_timesteps": total_timesteps,
                    "n_envs": n_envs, "lr": lr,
                    "lr_schedule": lr_schedule,
                    "reward_preset": reward_preset,
                    "ent_coef": ent_coef,
                    "ent_coef_final": ent_coef_final,
                    "gamma": gamma, "n_steps": n_steps,
                    "batch_size": batch_size,
                    "use_reward_norm": use_reward_norm,
                },
                verbose=1,
            )
            callbacks.append(trackio_cb)
            print("Trackio logging: ON")
        except ImportError:
            print("Warning: trackio not installed, skipping Trackio logging")

    print("Start training...")
    print(f"Device: {model.device}")
    print("-" * 50)

    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=progress_bar,
    )
    elapsed_seconds = time.monotonic() - train_started_at

    # Save model
    final_model_path = os.path.join(model_dir, "final_model")
    model.save(final_model_path)
    print(f"Training completed. Final model saved to: {final_model_path}")

    if vec_normalize is not None:
        norm_path = os.path.join(model_dir, "vec_normalize.pkl")
        vec_normalize.save(norm_path)
        print(f"VecNormalize stats saved to: {norm_path}")

    if push_to_hub:
        try:
            from training.hub import push_model_to_hub
            training_config = {
                "total_timesteps": total_timesteps, "n_envs": n_envs,
                "lr": lr, "lr_schedule": lr_schedule,
                "reward_preset": reward_preset,
                "ent_coef": ent_coef, "gamma": gamma,
                "use_reward_norm": use_reward_norm,
            }
            push_model_to_hub(
                model_path=final_model_path,
                repo_id=hub_repo_id,
                training_config=training_config,
                vec_normalize_path=(
                    os.path.join(model_dir, "vec_normalize.pkl")
                    if vec_normalize is not None else None
                ),
            )
        except ImportError:
            print("Warning: huggingface-sb3 not installed, skipping Hub push")
        except Exception as e:
            print(f"Warning: Hub push failed: {e}")

    best_model_path = os.path.join(model_dir, "best_model", "best_model")
    norm_path = (
        os.path.join(model_dir, "vec_normalize.pkl")
        if vec_normalize is not None else ""
    )
    summary = {
        "experiment_tag": experiment_tag,
        "requested_timesteps": int(total_timesteps),
        "completed_timesteps": int(model.num_timesteps),
        "elapsed_seconds": float(
            time_budget_callback.elapsed_seconds
            if time_budget_callback is not None
            else elapsed_seconds
        ),
        "wall_time_budget_seconds": (
            float(max_wall_time_seconds) if max_wall_time_seconds > 0 else None
        ),
        "stopped_by_time_budget": (
            bool(time_budget_callback.stop_triggered)
            if time_budget_callback is not None else False
        ),
        "best_eval_mean_reward": _finite_or_none(eval_callback.best_mean_reward),
        "best_eval_mean_shots": _finite_or_none(eval_callback.best_mean_shots),
        "last_eval_mean_reward": _finite_or_none(eval_callback.last_mean_reward),
        "last_eval_mean_shots": _finite_or_none(eval_callback.last_mean_shots),
        "model_dir": model_dir,
        "log_dir": log_dir,
        "final_model_path": final_model_path,
        "best_model_path": best_model_path if os.path.exists(best_model_path + ".zip") else "",
        "vec_normalize_path": norm_path if norm_path and os.path.exists(norm_path) else "",
        "reward_preset": reward_preset,
        "fire_only": bool(fire_only),
        "n_envs": int(n_envs),
        "seed": int(seed),
        "enemy_move_prob": float(enemy_move_prob),
        "enemy_move_max": int(enemy_move_max),
        "lr": float(lr),
        "batch_size": int(batch_size),
        "n_steps": int(n_steps),
        "device": str(model.device),
        "requested_device": str(device),
    }
    _write_summary(summary_path, summary)
    print("Training summary:")
    print(
        f"  completed_timesteps={summary['completed_timesteps']}, "
        f"elapsed_seconds={summary['elapsed_seconds']:.1f}"
    )
    if summary["best_eval_mean_shots"] is not None:
        print(
            f"  best_eval_mean_shots={summary['best_eval_mean_shots']:.2f}, "
            f"last_eval_mean_shots={summary['last_eval_mean_shots']:.2f}"
        )
    if summary_path:
        print(f"  summary_path={summary_path}")

    vec_env.close()
    return model


def parse_args():
    p = argparse.ArgumentParser(description="Train PPO on Battleship V2")
    p.add_argument("--total_timesteps", type=int, default=5_000_000)
    p.add_argument("--n_envs", type=int, default=8)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--n_steps", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--n_epochs", type=int, default=3)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--clip_range", type=float, default=0.15)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--eval_freq", type=int, default=50000)
    p.add_argument("--n_eval_episodes", type=int, default=50)
    p.add_argument("--save_freq", type=int, default=100000)
    p.add_argument("--reward_preset", type=str, default="converge",
                    choices=list(REWARD_PRESETS.keys()))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model_dir", type=str, default="models")
    p.add_argument("--log_dir", type=str, default="logs")
    p.add_argument("--policy", type=str, default="CnnPolicy",
                    choices=["MlpPolicy", "CnnPolicy"])
    p.add_argument("--progress_bar", action="store_true", default=False)
    p.add_argument("--use_subproc", action="store_true", default=False,
                    help="Use SubprocVecEnv instead of DummyVecEnv")

    p.add_argument("--lr_schedule", type=str, default="constant",
                    choices=["constant", "linear"],
                    help="Learning rate schedule")
    p.add_argument("--use_reward_norm", action="store_true", default=True,
                    help="Wrap env with VecNormalize (reward only)")
    p.add_argument("--no_reward_norm", action="store_false", dest="use_reward_norm",
                    help="Disable VecNormalize reward normalization")
    p.add_argument("--ent_coef_final", type=float, default=0.001,
                    help="Final entropy coefficient for annealing")
    p.add_argument("--use_trackio", action="store_true", default=False)
    p.add_argument("--trackio_project", type=str, default="battleship-rl")
    p.add_argument("--trackio_space_id", type=str, default="")
    p.add_argument("--trackio_log_freq", type=int, default=1000)
    p.add_argument("--push_to_hub", action="store_true", default=False)
    p.add_argument("--hub_repo_id", type=str, default="Hanks1234/battleship-ppo")
    p.add_argument("--enemy_move_prob", type=float, default=0.0,
                    help="Per-step probability of enemy move (0 to disable)")
    p.add_argument("--enemy_move_max", type=int, default=0,
                    help="Max enemy moves per game (0 to disable)")
    p.add_argument("--fire_only", action="store_true", default=True,
                    help="Fire-only mode (no sonar actions)")
    p.add_argument("--no_fire_only", action="store_false", dest="fire_only",
                    help="Enable sonar actions")
    p.add_argument("--load_model", type=str, default="",
                    help="Path to pretrained model to continue training from")
    p.add_argument("--max_wall_time_seconds", type=float, default=0.0,
                    help="Stop training after this wall-clock budget in seconds")
    p.add_argument("--summary_path", type=str, default="",
                    help="Write a JSON training summary to this path")
    p.add_argument("--experiment_tag", type=str, default="",
                    help="Optional experiment label stored in the training summary")
    p.add_argument("--device", type=str, default="auto",
                    choices=["auto", "smart", "cpu", "cuda"],
                    help="Device selection for PPO policy/value updates; 'auto'/'smart' use repo-specific heuristics")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(**vars(args))
