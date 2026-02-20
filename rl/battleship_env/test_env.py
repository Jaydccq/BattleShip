from __future__ import annotations

import sys
import os
import traceback

import numpy as np


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_RL_ROOT = os.path.dirname(_THIS_DIR)
if _RL_ROOT not in sys.path:
    sys.path.insert(0, _RL_ROOT)

from battleship_env.ship_shapes import get_ship_coords, Z_UP_SHAPE
from battleship_env.board import Board
from battleship_env.env import BattleshipEnv



def test_submarine_h():
    coords = get_ship_coords("Submarine", 0, 0, "H")
    assert coords == [(0, 0), (0, 1)], f"Expected [(0,0),(0,1)], got {coords}"


def test_submarine_v():
    coords = get_ship_coords("Submarine", 0, 0, "V")
    assert coords == [(0, 0), (1, 0)], f"Expected [(0,0),(1,0)], got {coords}"


def test_destroyer_h():
    coords = get_ship_coords("Destroyer", 0, 0, "H")
    assert coords == [(0, 0), (0, 1), (0, 2)], (
        f"Expected [(0,0),(0,1),(0,2)], got {coords}"
    )


def test_destroyer_v():
    coords = get_ship_coords("Destroyer", 0, 0, "V")
    assert coords == [(0, 0), (1, 0), (2, 0)], (
        f"Expected [(0,0),(1,0),(2,0)], got {coords}"
    )


def test_t_shape_up():
    coords = get_ship_coords("Battleship", 0, 0, "U")
    expected = {(0, 1), (1, 0), (1, 1), (1, 2)}
    assert set(coords) == expected, f"Expected {expected}, got {set(coords)}"


def test_z_shape_up():
    coords = get_ship_coords("Carrier", 0, 0, "U")
    expected = {(0, 0), (1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (4, 1)}
    assert set(coords) == expected, f"Expected {expected}, got {set(coords)}"


def test_z_shape_size():
    for orient in ["U", "R", "D", "L"]:
        coords = get_ship_coords("Carrier", 0, 0, orient)
        assert len(coords) == 7, (
            f"Carrier orient={orient} should have 7 cells, got {len(coords)}"
        )



def test_board_place_and_fire():
    board = Board()
    ship = board.try_place_ship("Submarine", 0, 0, "H")
    assert ship is not None, "Expected successful placement"

    hit1, sunk1 = board.fire_at(0, 0)
    assert hit1 is not None, "Expected a hit at (0,0)"
    assert not sunk1, "Ship should not be sunk after one hit"

    hit2, sunk2 = board.fire_at(0, 1)
    assert hit2 is not None, "Expected a hit at (0,1)"
    assert sunk2, "Ship should be sunk after second hit"


def test_board_collision():
    board = Board()
    first = board.try_place_ship("Submarine", 0, 0, "H")
    assert first is not None, "First placement should succeed"

    second = board.try_place_ship("Submarine", 0, 0, "V")
    assert second is None, "Overlapping placement should return None"


def test_board_out_of_bounds():
    board = Board()
    result = board.try_place_ship("Submarine", 19, 0, "V")
    assert result is None, "Out-of-bounds placement should return None"


def test_board_fleet_random():
    board = Board()
    rng = np.random.default_rng(42)
    success = board.place_fleet_random(rng)
    assert success, "Fleet placement should succeed"
    assert len(board.ships) == 10, (
        f"Expected 10 ships, got {len(board.ships)}"
    )
    total_cells = sum(len(s.coords) for s in board.ships)
    assert total_cells == 39, (
        f"Expected 39 total cells, got {total_cells}"
    )


def test_board_sonar():
    board = Board()
    ship = board.try_place_ship("Submarine", 5, 5, "H")
    assert ship is not None, "Submarine placement at (5,5) H should succeed"

    result = board.sonar_scan(5, 5)
    assert result["Submarine"] >= 1, (
        f"Expected at least 1 Submarine cell in sonar scan, got {result}"
    )


def test_env_reset():
    env = BattleshipEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == (5, 20, 10), (
        f"Expected obs shape (5,20,10), got {obs.shape}"
    )
    assert info["ships_remaining"] == 10, (
        f"Expected 10 ships remaining, got {info['ships_remaining']}"
    )


def test_env_action_mask():
    env = BattleshipEnv()
    env.reset(seed=1)

    mask = env.action_masks()
    assert mask.sum() == 200, (
        f"Expected 200 valid actions at start, got {mask.sum()}"
    )

    first_action = int(np.where(mask)[0][0])
    env.step(first_action)

    mask_after = env.action_masks()
    assert mask_after.sum() == 199, (
        f"Expected 199 valid actions after one step, got {mask_after.sum()}"
    )


def test_env_repeat_penalty():
    env = BattleshipEnv(reward_repeat=-1.0, reward_step=-0.01)
    env.reset(seed=2)

    action = 0
    env.step(action)

    _, reward2, _, _, _ = env.step(action)
    assert reward2 < 0, (
        f"Expected negative reward on repeat shot, got {reward2}"
    )
    assert reward2 <= -1.0, (
        f"Expected reward <= -1.0 on repeat shot, got {reward2}"
    )


def test_env_full_game():
    env = BattleshipEnv()
    obs, _ = env.reset(seed=7)
    rng = np.random.default_rng(7)

    terminated = False
    steps = 0
    max_steps = 200

    while not terminated and steps < max_steps:
        mask = env.action_masks()
        valid = np.where(mask)[0]
        if len(valid) == 0:
            break
        action = int(rng.choice(valid))
        obs, _, terminated, _, _ = env.step(action)
        steps += 1

    assert terminated, (
        f"Game did not terminate within {max_steps} random steps. Steps taken: {steps}"
    )


def _run_all():
    import types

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
    print("Running battleship_env tests...\n")
    _run_all()
