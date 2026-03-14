import os
import sys
import argparse
from typing import Optional

import numpy as np
import gymnasium as gym

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import battleship_env

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
import matplotlib.pyplot as plt
from agents.heuristic_agent import HeuristicAgent
from agents.random_agent import RandomAgent


def _mask_fn(env: gym.Env) -> np.ndarray:
    return env.unwrapped.action_masks()


def evaluate_agent(
    agent_type: str,
    model_path: Optional[str] = None,
    n_games: int = 500,
    seed: int = 0,
    reward_kwargs: Optional[dict] = None,
    enemy_move_prob: float = 0.0,
    enemy_move_max: int = 0,
    fire_only: bool = True,
) -> dict:

    env_kwargs = reward_kwargs or {}
    env_kwargs.update({
        "enemy_move_prob": enemy_move_prob,
        "enemy_move_max": enemy_move_max,
        "fire_only": fire_only,
    })
    env = gym.make("BattleshipV2-v0", **env_kwargs)
    rng = np.random.default_rng(seed)

    model = None
    agent = None
    if agent_type == "ppo":
        if model_path is None:
            raise ValueError("Model path must be provided for PPO agent.")
        model = MaskablePPO.load(model_path)
        env = ActionMasker(env, _mask_fn)
    elif agent_type == "heuristic":
        agent = HeuristicAgent()
    elif agent_type == "random":
        agent = RandomAgent()
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")

    shots_list = []
    sonars_list = []
    wins = 0

    for game in range(n_games):
        obs, info = env.reset(seed=seed + game)
        if agent is not None:
            agent.reset()

        done = False
        while not done:
            if agent_type == "ppo":
                action_mask = env.unwrapped.action_masks()
                action, _ = model.predict(obs, deterministic=True, action_masks=action_mask)
            else:
                action = agent.act(obs, rng)
                if fire_only and action >= 200:
                    action = action % 200

            obs, reward, terminated, truncated, info = env.step(action)
            if agent_type == "heuristic":
                agent.update(action, obs, reward, info)
            done = terminated or truncated

        shots_list.append(info["total_shots"])
        sonars_list.append(info.get("total_sonars", 0))
        if info["ships_remaining"] == 0:
            wins += 1

        if (game + 1) % 100 == 0:
            print(f"  {agent_type}: {game + 1}/{n_games} complete,"
                  f" wins: {wins}, avg shots: {np.mean(shots_list) if shots_list else 0}")
    env.close()

    return {
        "agent": agent_type,
        "n_games": n_games,
        "wins": wins,
        "win_rate": wins / n_games,
        "avg_shots": float(np.mean(shots_list)),
        "median_shots": float(np.median(shots_list)),
        "min_shots": int(np.min(shots_list)),
        "max_shots": int(np.max(shots_list)),
        "std_shots": float(np.std(shots_list)),
        "p25_shots": float(np.percentile(shots_list, 25)),
        "p75_shots": float(np.percentile(shots_list, 75)),
        "avg_sonars": float(np.mean(sonars_list)),
        "shots_list": shots_list,
    }


def print_results(results):
    print()
    print("=" * 85)
    print(f"{'Agent':<12} {'Games':<8} {'Win Rate':<8} {'Avg':<8} {'Median':<8} "
          f"{'Min':<6} {'Max':<6} {'p25':<8} {'P75':<8} {'Sonars':<8}")
    print("=" * 85)
    for r in results:
        print(f"{r['agent']:<12} {r['n_games']:<8} "
              f"{r['win_rate']*100:<7.1f}% "
              f"{r['avg_shots']:<8.1f} {r['median_shots']:<8.1f} "
              f"{r['min_shots']:<6} {r['max_shots']:<6} "
              f"{r['p25_shots']:<8.1f} {r['p75_shots']:<8.1f} "
              f"{r['avg_sonars']:<8.1f}")
    print("=" * 85)

def plot_comparison(results: list[dict]):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    agents = [r["agent"] for r in results]
    avgs = [r["avg_shots"] for r in results]
    stds = [r["std_shots"] for r in results]
    colors = ["#ff9999", "#99ccff", "#99ff99", "#ffcc99"]

    bars = ax.bar(agents, avgs, yerr=stds, capsize=5,
                  color=colors[:len(agents)], edgecolor="black", linewidth=0.5)

    for bar, avg in zip(bars, avgs):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 2,
            f"{avg:.1f}",
            ha="center", va="bottom", fontweight="bold", fontsize=11,
        )

    ax.set_title("Average Shots to Win", fontsize=14)
    ax.set_ylabel("Average Shots", fontsize=12)
    ax.set_ylim(0, max(avgs) * 1.2)

    ax2 = axes[1]
    for r, color in zip(results, colors):
        ax2.hist(
            r["shots_list"], bins=30, alpha=0.5,
            label=f'{r["agent"]} (avg={r["avg_shots"]:.1f})',
            color=color, edgecolor="black", linewidth=0.3,
        )

    ax2.set_title("Distribution of Shots to Win", fontsize=14)
    ax2.set_xlabel("Shots to Win", fontsize=12)
    ax2.set_ylabel("Frequency", fontsize=12)
    ax2.legend()
    plt.tight_layout()
    return fig


def _resolve_model_path(args) -> Optional[str]:
    if args.from_hub:
        try:
            from training.hub import load_model_from_hub
            model = load_model_from_hub(
                repo_id=args.hub_repo_id,
                filename=args.hub_filename,
            )
            local_path = "models/_hub_model"
            os.makedirs("models", exist_ok=True)
            model.save(local_path)
            return local_path
        except Exception as e:
            print(f"Failed to load model from Hub: {e}")
            return None

    model_file = args.model_path
    model_file_check = model_file if model_file.endswith(".zip") else model_file + ".zip"
    if os.path.exists(model_file_check) or os.path.exists(model_file):
        return args.model_path
    print(f"Can not find model file {model_file}")
    return None


def main():
    parser = argparse.ArgumentParser(description="Evaluate Battleship agents")
    parser.add_argument("--model_path", type=str, default="models/final_model")
    parser.add_argument("--n_games", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    # HuggingFace Hub
    parser.add_argument("--from_hub", action="store_true", default=False,
                        help="Load PPO model from HuggingFace Hub")
    parser.add_argument("--hub_repo_id", type=str, default="Hanks1234/battleship-ppo")
    parser.add_argument("--hub_filename", type=str, default="final_model.zip")
    parser.add_argument("--enemy_move_prob", type=float, default=0.0)
    parser.add_argument("--enemy_move_max", type=int, default=0)
    parser.add_argument("--fire_only", action="store_true", default=True)
    parser.add_argument("--no_fire_only", action="store_false", dest="fire_only")
    args = parser.parse_args()

    v2_kwargs = dict(
        enemy_move_prob=args.enemy_move_prob,
        enemy_move_max=args.enemy_move_max,
        fire_only=args.fire_only,
    )

    results = []

    print("Evaluate Random agent...")
    results.append(evaluate_agent(
        "random", n_games=args.n_games, seed=args.seed, **v2_kwargs
    ))

    print("Evaluate Heuristic agent...")
    results.append(evaluate_agent(
        "heuristic", n_games=args.n_games, seed=args.seed, **v2_kwargs
    ))

    model_path = _resolve_model_path(args)
    if model_path is not None:
        print("Evaluate PPO agent...")
        results.append(evaluate_agent(
            "ppo", model_path=model_path,
            n_games=args.n_games, seed=args.seed, **v2_kwargs
        ))

    print_results(results)
    fig = plot_comparison(results)
    fig.savefig("evaluation_results.png", dpi=150, bbox_inches="tight")



if __name__ == "__main__":
    main()
