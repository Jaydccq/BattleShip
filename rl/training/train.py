import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym

from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
import battleship_env

from training.callbacks import BattleshipMetricsCallback
from training.reward import REWARD_PRESETS


class BattleshipCNN(BaseFeaturesExtractor):

    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        n_channels = observation_space.shape[0]  # 5
        self.cnn = nn.Sequential(
            nn.Conv2d(n_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        # Compute flattened size: 64 channels * 20 rows * 10 cols = 12800
        with torch.no_grad():
            sample = torch.zeros(1, *observation_space.shape)
            n_flat = self.cnn(sample).shape[1]
        self.linear = nn.Sequential(
            nn.Linear(n_flat, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations):
        return self.linear(self.cnn(observations))
class MaskedEvalCallback(BaseCallback):

    def __init__(self, eval_env_fn, n_eval_episodes=50, eval_freq=5000,
                 best_model_save_path=None, verbose=0):
        super().__init__(verbose)
        self.eval_env_fn = eval_env_fn
        self.n_eval_episodes = n_eval_episodes
        self.eval_freq = eval_freq
        self.best_model_save_path = best_model_save_path
        self.best_mean_shots = float("inf")

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq != 0:
            return True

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

        mean_reward = np.mean(episode_rewards)
        mean_shots = np.mean(episode_shots)

        self.logger.record("eval/mean_reward", mean_reward)
        self.logger.record("eval/mean_shots", mean_shots)

        if self.verbose:
            print(f"  Eval ({self.n_eval_episodes} eps): "
                  f"reward={mean_reward:.1f}, shots={mean_shots:.1f}")

        if mean_shots < self.best_mean_shots and self.best_model_save_path:
            self.best_mean_shots = mean_shots
            os.makedirs(self.best_model_save_path, exist_ok=True)
            self.model.save(os.path.join(self.best_model_save_path, "best_model"))
            if self.verbose:
                print(f"  New best model! shots={mean_shots:.1f}")

        return True


def _mask_fn(env: gym.Env) -> np.ndarray:
    return env.unwrapped.action_masks()

def make_env(seed, reward_kwargs):
    def _init():
        env = gym.make("BattleshipV2-v0", **reward_kwargs)
        env = ActionMasker(env, _mask_fn)  # SB3-contrib marker
        env.reset(seed=seed)
        return env
    return _init

def train(
    total_timesteps: int = 1_000_000,
    n_envs: int = 16,
    lr: float = 2.5e-4,
    n_steps: int = 512,
    batch_size: int = 128,
    n_epochs: int = 10,
    gamma: float = 0.99,
    ent_coef: float = 0.01,
    clip_range: float = 0.2,
    eval_freq: int = 50000,
    n_eval_episodes: int = 50,
    save_freq: int = 100000,
    reward_preset: str = "default",
    seed: int = 42,
    model_dir: str = "models",
    log_dir: str = "logs",
    policy: str = "CnnPolicy",
    progress_bar: bool = False,
    use_subproc: bool = False,
) -> MaskablePPO:
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    reward_kwargs = REWARD_PRESETS.get(reward_preset, REWARD_PRESETS["default"])
    print(f"Reward preset: {reward_preset}")
    print(f"Reward parameters: {reward_kwargs}")


    VecEnvCls = SubprocVecEnv if use_subproc else DummyVecEnv

    print(f"Creating {n_envs} environments ({'SubprocVecEnv' if use_subproc else 'DummyVecEnv'})...")
    train_env_fns = [
        make_env(seed=seed + i, reward_kwargs=reward_kwargs)
        for i in range(n_envs)
    ]
    vec_env = VecEnvCls(train_env_fns)
    vec_env = VecMonitor(vec_env)

    def _make_eval_env():
        e = gym.make("BattleshipV2-v0", **reward_kwargs)
        e = ActionMasker(e, _mask_fn)
        return e

    policy_kwargs = {}
    if policy == "CnnPolicy":
        policy_kwargs["features_extractor_class"] = BattleshipCNN
        policy_kwargs["features_extractor_kwargs"] = {"features_dim": 256}
        policy_kwargs["normalize_images"] = False

    print(f"Creating MaskablePPO with policy: {policy}")
    model = MaskablePPO(
        policy,
        vec_env,
        learning_rate=lr,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        ent_coef=ent_coef,
        clip_range=clip_range,
        verbose=1,
        tensorboard_log=log_dir,
        device="auto",
        seed=seed,
        policy_kwargs=policy_kwargs,
    )

    callback = [
        MaskedEvalCallback(
            eval_env_fn=_make_eval_env,
            n_eval_episodes=n_eval_episodes,
            eval_freq=max(1, eval_freq // n_envs),
            best_model_save_path=os.path.join(model_dir, "best_model"),
            verbose=1,
        ),
        CheckpointCallback(
            save_freq=max(save_freq // n_envs, 1),
            save_path=os.path.join(model_dir, "checkpoints"),
            name_prefix="ppo_battleship",
        ),
        BattleshipMetricsCallback(eval_freq=10000, verbose=1),
    ]

    print("Start training...")
    print(f"Device: {model.device} ")
    print("-" * 50)

    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        progress_bar=progress_bar,
    )

    final_model_path = os.path.join(model_dir, "final_model")
    model.save(final_model_path)
    print(f"Training completed. Final model saved to: {final_model_path}")


    vec_env.close()
    return model


def parse_args():
    p = argparse.ArgumentParser(description="Train PPO on Battleship V2")
    p.add_argument("--total_timesteps", type=int, default=1_000_000)
    p.add_argument("--n_envs", type=int, default=16)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--n_steps", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--n_epochs", type=int, default=10)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--clip_range", type=float, default=0.2)
    p.add_argument("--eval_freq", type=int, default=50000)
    p.add_argument("--n_eval_episodes", type=int, default=50)
    p.add_argument("--save_freq", type=int, default=100000)
    p.add_argument("--reward_preset", type=str, default="default",
                    choices=["default", "dense", "sparse"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model_dir", type=str, default="models")
    p.add_argument("--log_dir", type=str, default="logs")
    p.add_argument("--policy", type=str, default="CnnPolicy",
                    choices=["MlpPolicy", "CnnPolicy"])
    p.add_argument("--progress_bar", action="store_true", default=False)
    p.add_argument("--use_subproc", action="store_true", default=False,
                    help="Use SubprocVecEnv instead of DummyVecEnv")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(**vars(args))





