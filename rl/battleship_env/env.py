from __future__ import annotations

from typing import Any, Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from battleship_env.board import Board, Ship
from battleship_env.ship_shapes import INITIAL_REMAINING_SIZES


_BOARD_HEIGHT = 20
_BOARD_WIDTH = 10
_NUM_CHANNELS = 5

_CH_HITS = 0
_CH_MISSES = 1
_CH_UNFIRED = 2
_CH_SUNK = 3
_CH_SONAR_ZERO = 4

_SYM_UNFIRED = "."
_SYM_HIT = "*"
_SYM_MISS = "X"
_SYM_SUNK = "#"
_SYM_SONAR_ZERO = "~"


class BattleshipEnv(gym.Env):

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        board_width: int = _BOARD_WIDTH,
        board_height: int = _BOARD_HEIGHT,
        reward_hit: float = 1.0,
        reward_sink: float = 10.0,
        reward_win: float = 100.0,
        reward_miss: float = -0.1,
        reward_repeat: float = -1.0,
        reward_step: float = -0.01,
        sonar_enabled: bool = True,
        move_enabled: bool = False,
    ) -> None:
        super().__init__()

        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode '{render_mode}'. "
                f"Supported: {self.metadata['render_modes']}"
            )

        self.render_mode = render_mode
        self.board_width = board_width
        self.board_height = board_height

        self.reward_hit = reward_hit
        self.reward_sink = reward_sink
        self.reward_win = reward_win
        self.reward_miss = reward_miss
        self.reward_repeat = reward_repeat
        self.reward_step = reward_step

        self.sonar_enabled = sonar_enabled
        self.move_enabled = move_enabled

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(_NUM_CHANNELS, board_height, board_width),
            dtype=np.float32,
        )

        self.action_space = spaces.Discrete(board_height * board_width)

        self._enemy_board: Optional[Board] = None
        self._hits = np.zeros((board_height, board_width), dtype=np.float32)
        self._misses = np.zeros((board_height, board_width), dtype=np.float32)
        self._unfired = np.ones((board_height, board_width), dtype=np.float32)
        self._sunk_cells = np.zeros((board_height, board_width), dtype=np.float32)
        self._sonar_zero = np.zeros((board_height, board_width), dtype=np.float32)

        self.remaining_sizes: list[int] = []
        self.sonar_remaining: int = 3
        self.consecutive_misses: int = 0
        self.total_shots: int = 0

    def reset(self,*,seed: Optional[int] = None,options: Optional[dict[str, Any]] = None,) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        self._enemy_board = Board(
            width=self.board_width,
            height=self.board_height,
        )
        self._enemy_board.place_fleet_random(self.np_random)

        self._hits = np.zeros((self.board_height, self.board_width), dtype=np.float32)
        self._misses = np.zeros((self.board_height, self.board_width), dtype=np.float32)
        self._unfired = np.ones((self.board_height, self.board_width), dtype=np.float32)
        self._sunk_cells = np.zeros((self.board_height, self.board_width), dtype=np.float32)
        self._sonar_zero = np.zeros((self.board_height, self.board_width), dtype=np.float32)

        self.remaining_sizes = list(INITIAL_REMAINING_SIZES)
        self.sonar_remaining = 3
        self.consecutive_misses = 0
        self.total_shots = 0

        return self._get_obs(), self._get_info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:

        assert self._enemy_board is not None, "Call reset() before step()."

        row = int(action) // self.board_width
        col = int(action) % self.board_width

        if self.sonar_enabled:
            self._try_sonar()

        if self._unfired[row, col] == 0.0:
            reward = self.reward_repeat + self.reward_step
            obs = self._get_obs()
            info = self._get_info()
            return obs, reward, False, False, info

        self._unfired[row, col] = 0.0
        self.total_shots += 1

        hit_ship, is_sunk = self._enemy_board.fire_at(row, col)

        reward = self.reward_step
        terminated = False

        if hit_ship is not None:
            reward += self.reward_hit
            self._hits[row, col] = 1.0
            self.consecutive_misses = 0

            if is_sunk:
                reward += self.reward_sink
                for (sr, sc) in hit_ship.coords:
                    self._sunk_cells[sr, sc] = 1.0
                ship_size = hit_ship.size  # property, not method
                if ship_size in self.remaining_sizes:
                    self.remaining_sizes.remove(ship_size)

                if len(self.remaining_sizes) == 0:
                    reward += self.reward_win
                    terminated = True
        else:
            reward += self.reward_miss
            self._misses[row, col] = 1.0
            self.consecutive_misses += 1

        obs = self._get_obs()
        info = self._get_info()
        return obs, reward, terminated, False, info

    def render(self) -> Optional[str]:
        if self.render_mode != "ansi":
            return None

        col_header = "  " + " ".join(str(c) for c in range(self.board_width))
        rows = [col_header]
        row_labels = [chr(ord("A") + r) for r in range(self.board_height)]

        for r in range(self.board_height):
            cells = []
            for c in range(self.board_width):
                if self._sunk_cells[r, c]:
                    cells.append(_SYM_SUNK)
                elif self._hits[r, c]:
                    cells.append(_SYM_HIT)
                elif self._misses[r, c]:
                    cells.append(_SYM_MISS)
                elif self._sonar_zero[r, c]:
                    cells.append(_SYM_SONAR_ZERO)
                else:
                    cells.append(_SYM_UNFIRED)
            rows.append(f"{row_labels[r]} " + " ".join(cells))

        return "\n".join(rows)

    def close(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Action masking
    # ------------------------------------------------------------------

    def action_masks(self) -> np.ndarray:
        return self._unfired.flatten().astype(bool)

    def _get_obs(self) -> np.ndarray:
        obs = np.stack(
            [
                self._hits,
                self._misses,
                self._unfired,
                self._sunk_cells,
                self._sonar_zero,
            ],
            axis=0,
        ).astype(np.float32)
        return obs

    def _get_info(self) -> dict[str, Any]:
        return {
            "total_shots": self.total_shots,
            "ships_remaining": len(self.remaining_sizes),
            "remaining_sizes": list(self.remaining_sizes),
            "sonar_remaining": self.sonar_remaining,
        }

    def _try_sonar(self) -> None:
        if not (
            self.sonar_remaining > 0
            and self.consecutive_misses >= 8
            and len(self.remaining_sizes) <= 4
        ):
            return

        assert self._enemy_board is not None

        best_center: Optional[tuple[int, int]] = None
        best_unfired: int = 0

        for r in range(self.board_height):
            for c in range(self.board_width):
                unfired_count = self._count_diamond_unfired(r, c, radius=3)
                if unfired_count > 5 and unfired_count > best_unfired:
                    best_unfired = unfired_count
                    best_center = (r, c)

        if best_center is None:
            return

        cr, cc = best_center
        scan_result = self._enemy_board.sonar_scan(cr, cc)
        self.sonar_remaining -= 1

        total_ship_cells = sum(scan_result.values())
        if total_ship_cells == 0:
            for r in range(self.board_height):
                for c in range(self.board_width):
                    if abs(r - cr) + abs(c - cc) <= 3:
                        self._sonar_zero[r, c] = 1.0

    def _count_diamond_unfired(self, cr: int, cc: int, radius: int) -> int:
        count = 0
        for r in range(
            max(0, cr - radius), min(self.board_height, cr + radius + 1)
        ):
            for c in range(
                max(0, cc - radius), min(self.board_width, cc + radius + 1)
            ):
                if abs(r - cr) + abs(c - cc) <= radius:
                    if self._unfired[r, c]:
                        count += 1
        return count
