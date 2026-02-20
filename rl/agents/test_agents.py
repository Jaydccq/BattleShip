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



def test_random_agent_plays():
    env = BattleshipEnv()
    obs, _ = env.reset(seed=10)
    agent = RandomAgent()
    rng = np.random.default_rng(10)

    seen_actions = set()
    for _ in range(10):
        action = agent.act(obs, rng)
        assert 0 <= action < 200, (
            f"Action {action} is out of the valid range [0, 200)"
        )
        assert action not in seen_actions, (
            f"RandomAgent repeated action {action}"
        )
        seen_actions.add(action)
        obs, _, terminated, _, _ = env.step(action)
        if terminated:
            break


def test_heuristic_agent_plays():
    env = BattleshipEnv()
    obs, _ = env.reset(seed=42)
    agent = HeuristicAgent()
    rng = np.random.default_rng(42)

    terminated = False
    steps = 0
    max_steps = 500

    while not terminated and steps < max_steps:
        action = agent.act(obs, rng)
        obs, reward, terminated, truncated, info = env.step(action)
        agent.update(action, obs, reward, info)
        steps += 1

    assert terminated, (
        f"HeuristicAgent did not finish the game within {max_steps} steps. "
        f"Steps taken: {steps}"
    )


def test_heuristic_no_repeats():
    env = BattleshipEnv()
    obs, _ = env.reset(seed=99)
    agent = HeuristicAgent()
    rng = np.random.default_rng(99)

    fired = set()
    terminated = False
    steps = 0
    max_steps = 500

    while not terminated and steps < max_steps:
        action = agent.act(obs, rng)

        row, col = divmod(action, env.board_width)
        coord = (row, col)
        assert coord not in fired, (
            f"HeuristicAgent repeated shot at {coord} on step {steps + 1}"
        )
        fired.add(coord)

        obs, reward, terminated, truncated, info = env.step(action)
        agent.update(action, obs, reward, info)
        steps += 1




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
