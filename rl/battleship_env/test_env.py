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


# ─── Board tests ────────────────────────────────────────────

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


# Env tests 

def test_env_reset():
    env = BattleshipEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == (12, 20, 10), (
        f"Expected obs shape (12,20,10), got {obs.shape}"
    )
    assert info["ships_remaining"] == 10


def test_env_v2_obs_shape():
    env = BattleshipEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == (12, 20, 10), (
        f"Expected obs shape (12,20,10), got {obs.shape}"
    )


def test_env_remaining_ship_channels():
    """Test that observation includes remaining ship type channels."""
    import gymnasium as gym
    env = gym.make("BattleshipV2-v0", fire_only=True)
    obs, info = env.reset(seed=42)
    # Should have 12 channels now
    assert obs.shape == (12, 20, 10), f"Expected (12, 20, 10), got {obs.shape}"
    # Initially all ships remain: sub=2/2=1.0, dest=3/3=1.0, battle=3/3=1.0, carrier=2/2=1.0
    assert np.allclose(obs[7], 1.0), "Sub channel should be 1.0 initially"
    assert np.allclose(obs[8], 1.0), "Dest channel should be 1.0 initially"
    assert np.allclose(obs[9], 1.0), "Battle channel should be 1.0 initially"
    assert np.allclose(obs[10], 1.0), "Carrier channel should be 1.0 initially"
    env.close()


def test_env_occupancy_channel():
    """Test that occupancy probability map channel is present and valid."""
    import gymnasium as gym
    env = gym.make("BattleshipV2-v0", fire_only=True)
    obs, _ = env.reset(seed=42)
    assert obs.shape == (12, 20, 10), f"Expected (12, 20, 10), got {obs.shape}"

    occupancy = obs[11]
    # Occupancy should be in [0, 1]
    assert occupancy.min() >= 0.0
    assert occupancy.max() <= 1.0
    # Initially, all cells are unfired, so occupancy should be nonzero everywhere
    # (every cell can be part of at least one valid placement)
    assert occupancy.max() > 0.0
    # Center cells should have higher occupancy than corner cells
    # (more placements overlap center)
    center_val = occupancy[10, 5]
    corner_val = occupancy[0, 0]
    assert center_val >= corner_val, "Center should have >= occupancy than corner"
    env.close()


def test_env_v2_action_space():
    """Action space Discrete(400)."""
    env = BattleshipEnv()
    assert env.action_space.n == 400, (
        f"Expected Discrete(400), got Discrete({env.action_space.n})"
    )


def test_env_v2_action_mask_shape():
    env = BattleshipEnv()
    env.reset(seed=0)
    mask = env.action_masks()
    assert mask.shape == (400,), f"Expected mask shape (400,), got {mask.shape}"
    assert mask[:200].sum() == 200, "First 200 (fire) should all be True"
    assert mask[200:].sum() == 200, "Last 200 (sonar) should all be True"


def test_env_sonar_action():
    env = BattleshipEnv()
    env.reset(seed=42)

    unfired_before = env._unfired.sum()
    sonar_action = 200 + 50  # sonar at cell 50
    obs, reward, terminated, truncated, info = env.step(sonar_action)

    unfired_after = env._unfired.sum()
    assert unfired_after == unfired_before, (
        f"Sonar should not reduce unfired cells: before={unfired_before}, after={unfired_after}"
    )
    assert info["sonar_remaining"] == 2, (
        f"Expected sonar_remaining=2, got {info['sonar_remaining']}"
    )
    assert info["total_shots"] == 0, (
        f"Expected total_shots=0 after sonar, got {info['total_shots']}"
    )
    assert info["total_sonars"] == 1, (
        f"Expected total_sonars=1, got {info['total_sonars']}"
    )
    assert not terminated


def test_env_sonar_mask_exhausted():
    env = BattleshipEnv()
    env.reset(seed=0)

    for i in range(3):
        sonar_action = 200 + i * 10
        env.step(sonar_action)

    mask = env.action_masks()
    assert mask[200:].sum() == 0, (
        f"Expected 0 valid sonar actions after 3 uses, got {mask[200:].sum()}"
    )
    assert mask[:200].sum() == 200, (
        "Fire actions should still all be valid"
    )


def test_env_enemy_move():
    env = BattleshipEnv(
        enemy_move_prob=1.0, enemy_move_max=3,
    )
    env.reset(seed=123)

    coords_before = set()
    for ship in env._enemy_board.ships:
        for coord in ship.coords:
            coords_before.add(coord)

    # Fire several shots to trigger enemy moves
    rng = np.random.default_rng(123)
    for _ in range(20):
        mask = env.action_masks()
        valid = np.where(mask)[0]
        if len(valid) == 0:
            break
        action = int(rng.choice(valid))
        env.step(action)

    coords_after = set()
    for ship in env._enemy_board.ships:
        for coord in ship.coords:
            coords_after.add(coord)

    assert env.enemy_move_remaining < 3, (
        f"Expected enemy_move_remaining < 3, got {env.enemy_move_remaining}"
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
    env = BattleshipEnv(enemy_move_prob=0.05, enemy_move_max=3)
    obs, _ = env.reset(seed=77)
    rng = np.random.default_rng(77)

    terminated = False
    steps = 0
    max_steps = 300

    while not terminated and steps < max_steps:
        mask = env.action_masks()
        valid = np.where(mask)[0]
        if len(valid) == 0:
            break
        action = int(rng.choice(valid))
        obs, _, terminated, truncated, info = env.step(action)
        if truncated:
            break
        steps += 1

    assert terminated or truncated, (
        f"Game did not end within {max_steps} steps. Steps: {steps}"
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
