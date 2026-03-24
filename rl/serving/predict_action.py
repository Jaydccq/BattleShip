from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from typing import Any

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RL_ROOT = os.path.dirname(THIS_DIR)
if RL_ROOT not in sys.path:
    sys.path.insert(0, RL_ROOT)

from sb3_contrib import MaskablePPO

from battleship_env.board import Board, Ship
from battleship_env.env import BattleshipEnv
from training.hub import load_model_from_hub, load_model_for_inference


def _load_model(model_path: str | None, repo_id: str, filename: str) -> MaskablePPO:
    with contextlib.redirect_stdout(sys.stderr):
        if model_path:
            return load_model_for_inference(model_path)
        return load_model_from_hub(repo_id=repo_id, filename=filename)


def _cell_to_tuple(cell: Any) -> tuple[int, int]:
    if isinstance(cell, dict):
        return int(cell["row"]), int(cell["col"])
    return int(cell[0]), int(cell[1])


def _build_env_state(payload: dict[str, Any]) -> BattleshipEnv:
    board_width = int(payload["boardWidth"])
    board_height = int(payload["boardHeight"])
    env = BattleshipEnv(
        board_width=board_width,
        board_height=board_height,
        fire_only=False,
        enemy_move_prob=0.0,
        enemy_move_max=0,
    )

    board = Board(width=board_width, height=board_height)
    ships = payload.get("ships", [])
    for idx, ship_data in enumerate(ships):
        coords = [_cell_to_tuple(cell) for cell in ship_data.get("coordinates", [])]
        ship = Ship(ship_data["name"], coords, idx)
        for row, col in (_cell_to_tuple(cell) for cell in ship_data.get("hitCoordinates", [])):
            ship.record_hit(int(row), int(col))
        board.ships.append(ship)
    board.next_ship_id = len(board.ships)

    env._enemy_board = board
    env._hits = np.zeros((board_height, board_width), dtype=np.float32)
    env._misses = np.zeros((board_height, board_width), dtype=np.float32)
    env._unfired = np.ones((board_height, board_width), dtype=np.float32)
    env._sunk_cells = np.zeros((board_height, board_width), dtype=np.float32)

    for row, col in (_cell_to_tuple(cell) for cell in payload.get("enemyHits", [])):
        env._hits[int(row), int(col)] = 1.0
        env._unfired[int(row), int(col)] = 0.0

    for row, col in (_cell_to_tuple(cell) for cell in payload.get("enemyMisses", [])):
        env._misses[int(row), int(col)] = 1.0
        env._unfired[int(row), int(col)] = 0.0

    for ship_data in ships:
        coordinates = ship_data.get("coordinates", [])
        hit_coordinates = ship_data.get("hitCoordinates", [])
        if len(coordinates) == len(hit_coordinates):
            for row, col in (_cell_to_tuple(cell) for cell in coordinates):
                env._sunk_cells[int(row), int(col)] = 1.0

    env._sonar_scanned = np.array(payload.get("sonarScanned", []), dtype=np.float32)
    env._sonar_density = np.array(payload.get("sonarDensity", []), dtype=np.float32)

    remaining_sizes: list[int] = []
    for ship_data in ships:
        coordinates = ship_data.get("coordinates", [])
        hit_coordinates = ship_data.get("hitCoordinates", [])
        if len(coordinates) != len(hit_coordinates):
            remaining_sizes.append(len(coordinates))
    env.remaining_sizes = remaining_sizes
    env.sonar_remaining = int(payload.get("sonarRemaining", 0))
    env.total_sonars = int(payload.get("totalSonars", 0))
    env.total_shots = len(payload.get("enemyHits", [])) + len(payload.get("enemyMisses", []))
    env._step_count = env.total_shots + env.total_sonars
    env._occupancy_dirty = True
    env._occupancy_cache = np.zeros((board_height, board_width), dtype=np.float32)

    return env


def _build_obs(env: BattleshipEnv, channels: int) -> np.ndarray:
    if channels == 11:
        return env._get_obs()

    occupancy = env._get_occupancy()
    if channels == 5:
        return np.stack(
            [
                env._hits,
                env._misses,
                env._unfired,
                env._sunk_cells,
                occupancy,
            ],
            axis=0,
        ).astype(np.float32)

    if channels == 12:
        sub_frac = sum(1 for s in env.remaining_sizes if s == 2) / 2.0
        dest_frac = sum(1 for s in env.remaining_sizes if s == 3) / 3.0
        battle_frac = sum(1 for s in env.remaining_sizes if s == 4) / 3.0
        carrier_frac = sum(1 for s in env.remaining_sizes if s == 7) / 2.0
        h = env.board_height
        w = env.board_width
        sonar_empty = np.logical_and(
            env._sonar_scanned > 0.5,
            env._sonar_density <= 0.0,
        ).astype(np.float32)
        sonar_ship = np.logical_and(
            env._sonar_scanned > 0.5,
            env._sonar_density > 0.0,
        ).astype(np.float32)
        return np.stack(
            [
                env._hits,
                env._misses,
                env._unfired,
                env._sunk_cells,
                env._sonar_scanned,
                sonar_empty,
                sonar_ship,
                np.full((h, w), sub_frac, dtype=np.float32),
                np.full((h, w), dest_frac, dtype=np.float32),
                np.full((h, w), battle_frac, dtype=np.float32),
                np.full((h, w), carrier_frac, dtype=np.float32),
                occupancy,
            ],
            axis=0,
        ).astype(np.float32)

    raise ValueError(f"Unsupported observation channel count: {channels}")


def _build_action_mask(env: BattleshipEnv, action_space_n: int) -> np.ndarray:
    board_cells = env.board_height * env.board_width
    fire_mask = env._unfired.flatten().astype(bool)
    if action_space_n == board_cells:
        return fire_mask
    if action_space_n == board_cells * 2:
        return env.action_masks()
    raise ValueError(f"Unsupported action space size: {action_space_n}")


def _predict(model: MaskablePPO, payload: dict[str, Any]) -> dict[str, Any]:
    env = _build_env_state(payload)
    obs_shape = tuple(model.observation_space.shape)
    action_space_n = int(model.action_space.n)
    obs = _build_obs(env, obs_shape[0])
    mask = _build_action_mask(env, action_space_n)
    if not bool(mask.any()):
        raise ValueError("No valid actions remain for RL predictor")

    action, _ = model.predict(
        obs[np.newaxis, ...],
        deterministic=bool(payload.get("deterministic", True)),
        action_masks=mask[np.newaxis, ...],
    )
    action = int(np.asarray(action).reshape(-1)[0])
    board_cells = env.board_height * env.board_width
    if action >= board_cells:
        action_type = "sonar"
        action -= board_cells
    else:
        action_type = "fire"
    row = action // env.board_width
    col = action % env.board_width
    return {
        "actionType": action_type,
        "row": int(row),
        "col": int(col),
        "error": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict Battleship RL action from JSON payloads")
    parser.add_argument("--stdio", action="store_true", help="Read JSON requests line-by-line from stdin")
    parser.add_argument("--repo-id", default="Hanks1234/battleship-ppo-phase3")
    parser.add_argument("--filename", default="final_model.zip")
    parser.add_argument("--model-path", default="")
    args = parser.parse_args()

    model = _load_model(args.model_path or None, args.repo_id, args.filename)

    if not args.stdio:
        return 0

    sys.stdout.write("READY\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            result = _predict(model, payload)
        except Exception as exc:
            result = {
                "actionType": None,
                "row": -1,
                "col": -1,
                "error": str(exc),
            }
        sys.stdout.write(json.dumps(result) + "\n")
        sys.stdout.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
