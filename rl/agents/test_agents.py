from __future__ import annotations

import sys
import os
import traceback

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_RL_ROOT = os.path.dirname(_THIS_DIR)
if _RL_ROOT not in sys.path:
    sys.path.insert(0, _RL_ROOT)

from battleship_env.env import BattleshipEnv
from agents.random_agent import RandomAgent
from agents.heuristic_agent import HeuristicAgent


def test_random_agent_v2():
    env = BattleshipEnv()
    obs, _ = env.reset(seed=10)
    agent = RandomAgent()
    agent.reset()
    rng = np.random.default_rng(10)

    for _ in range(20):
        action = agent.act(obs, rng)
        assert 0 <= action < 400, (
            f"Action {action} out of range [0, 400)"
        )
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break


def test_heuristic_agent_v2():
    env = BattleshipEnv(enemy_move_prob=0.05, enemy_move_max=3)
    obs, _ = env.reset(seed=42)
    agent = HeuristicAgent()
    rng = np.random.default_rng(42)

    terminated = False
    steps = 0
    max_steps = 500

    while not terminated and steps < max_steps:
        action = agent.act(obs, rng)
        assert 0 <= action < 400, (
            f"Action {action} out of range [0, 400)"
        )
        obs, reward, terminated, truncated, info = env.step(action)
        agent.update(action, obs, reward, info)
        if truncated:
            break
        steps += 1

    assert terminated or truncated, (
        f"HeuristicAgent did not finish within {max_steps} steps."
    )


def test_random_agent_sonar_tracking():
    """Random agent properly tracks sonar usage."""
    env = BattleshipEnv()
    obs, _ = env.reset(seed=55)
    agent = RandomAgent()
    agent.reset()
    rng = np.random.default_rng(55)

    sonar_count = 0
    for _ in range(50):
        action = agent.act(obs, rng)
        if action >= 200:
            sonar_count += 1
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break

    assert sonar_count <= 3, (
        f"Random agent used {sonar_count} sonars, max should be 3"
    )



def _run_all():
    module = sys.modules[__name__]
    test_fns = [
        (name, obj)
        for name, obj in vars(module).items()
        if name.startswith("test_") and callable(obj)
    ]
    test_fns.sort(key=lambda pair: pair[0])

    passed = 0
    failed = 0

    for name, fn in test_fns:
        try:
            fn()
            print(f"  PASS  {name}")
            passed += 1
        except Exception:
            print(f"  FAIL  {name}")
            traceback.print_exc()
            failed += 1

    print(f"\n{passed} passed, {failed} failed out of {passed + failed} tests.")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    print("Running agents tests...\n")
    _run_all()
