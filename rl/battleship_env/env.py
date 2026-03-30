from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from battleship_env.belief import compute_occupancy_map
from battleship_env.board import Board
from battleship_env.ship_shapes import (
    INITIAL_REMAINING_SIZES,
    SHIP_TYPES,
    get_ship_bounding_box,
    get_ship_coords,
)


_BOARD_HEIGHT = 20
_BOARD_WIDTH = 10

_NUM_CHANNELS = 15

# Channel indices
_CH_HITS = 0
_CH_MISSES = 1
_CH_UNFIRED = 2
_CH_SUNK = 3
_CH_SONAR_SCANNED = 4   # binary: cells within any sonar diamond ever scanned
_CH_SONAR_DENSITY = 5   # density: total_ship_squares / diamond_cells for each scan
_CH_REMAIN_SUB = 6
_CH_REMAIN_DEST = 7
_CH_REMAIN_BATTLE = 8
_CH_REMAIN_CARRIER = 9
_CH_OCCUPANCY = 10
_CH_SONAR_SUB = 11      # submarine cells / diamond_cells per scan
_CH_SONAR_DES = 12      # destroyer cells / diamond_cells per scan
_CH_SONAR_BAT = 13      # battleship cells / diamond_cells per scan
_CH_SONAR_CAR = 14      # carrier cells / diamond_cells per scan

_SYM_UNFIRED = "."
_SYM_HIT = "*"
_SYM_MISS = "X"
_SYM_SUNK = "#"
_SYM_SONAR = "~"


class BattleshipEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        render_mode=None,
        board_width=_BOARD_WIDTH,
        board_height=_BOARD_HEIGHT,
        reward_hit=1.0,
        reward_sink=10.0,
        reward_win=100.0,
        reward_miss=-0.1,
        reward_repeat=-1.0,
        reward_step=-0.01,
        reward_sonar=0.0,
        reward_adjacency=0.0,
        reward_sonar_ship=0.0,
        reward_sonar_info_gain=0.0,
        enemy_move_prob=0.02,
        enemy_move_max=3,
        fire_only=False,
        legacy_obs=False,
    ):
        super().__init__()

        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode '{render_mode}'. "
                f"Supported: {self.metadata['render_modes']}"
            )

        self.render_mode = render_mode
        self.board_width = board_width
        self.board_height = board_height
        self._board_cells = board_height * board_width
        self._legacy_obs = legacy_obs

        self.reward_hit = reward_hit
        self.reward_sink = reward_sink
        self.reward_win = reward_win
        self.reward_miss = reward_miss
        self.reward_repeat = reward_repeat
        self.reward_step = reward_step
        self.reward_sonar = reward_sonar
        self.reward_adjacency = reward_adjacency
        self.reward_sonar_ship = reward_sonar_ship
        self.reward_sonar_info_gain = reward_sonar_info_gain

        self.enemy_move_prob = enemy_move_prob
        self.enemy_move_max = enemy_move_max
        self.fire_only = fire_only

        n_ch = 11 if legacy_obs else _NUM_CHANNELS
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(n_ch, board_height, board_width),
            dtype=np.float32,
        )

        if fire_only:
            self.action_space = spaces.Discrete(self._board_cells)
        else:
            self.action_space = spaces.Discrete(self._board_cells * 2)

        self._enemy_board = None
        self._hits = np.zeros((board_height, board_width), dtype=np.float32)
        self._misses = np.zeros((board_height, board_width), dtype=np.float32)
        self._unfired = np.ones((board_height, board_width), dtype=np.float32)
        self._sunk_cells = np.zeros((board_height, board_width), dtype=np.float32)

        self._sonar_scanned = np.zeros((board_height, board_width), dtype=np.float32)
        self._sonar_density = np.zeros((board_height, board_width), dtype=np.float32)
        self._sonar_sub = np.zeros((board_height, board_width), dtype=np.float32)
        self._sonar_des = np.zeros((board_height, board_width), dtype=np.float32)
        self._sonar_bat = np.zeros((board_height, board_width), dtype=np.float32)
        self._sonar_car = np.zeros((board_height, board_width), dtype=np.float32)
        self._sonar_history = []  # list of (row, col, type_counts_dict)

        self.remaining_sizes = []
        self.sonar_remaining = 3
        self.enemy_move_remaining = enemy_move_max
        self.consecutive_misses = 0
        self.total_shots = 0
        self.total_sonars = 0
        self._step_count = 0
        self._occupancy_dirty = True
        self._occupancy_cache = np.zeros((board_height, board_width), dtype=np.float32)
        self._max_steps = board_height * board_width + 40

    def reset(self, *, seed=None, options=None):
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
        self._sonar_scanned = np.zeros((self.board_height, self.board_width), dtype=np.float32)
        self._sonar_density = np.zeros((self.board_height, self.board_width), dtype=np.float32)
        self._sonar_sub = np.zeros((self.board_height, self.board_width), dtype=np.float32)
        self._sonar_des = np.zeros((self.board_height, self.board_width), dtype=np.float32)
        self._sonar_bat = np.zeros((self.board_height, self.board_width), dtype=np.float32)
        self._sonar_car = np.zeros((self.board_height, self.board_width), dtype=np.float32)
        self._sonar_history = []

        self.remaining_sizes = list(INITIAL_REMAINING_SIZES)
        self.sonar_remaining = 3
        self.enemy_move_remaining = self.enemy_move_max
        self.consecutive_misses = 0
        self.total_shots = 0
        self.total_sonars = 0
        self._step_count = 0
        self._occupancy_dirty = True
        self._occupancy_cache = np.zeros((self.board_height, self.board_width), dtype=np.float32)

        return self._get_obs(), self._get_info()

    def step(self, action):
        assert self._enemy_board is not None, "Call reset() before step()."

        action = int(action)
        self._step_count += 1

        is_sonar = (not self.fire_only) and (action >= self._board_cells)

        if is_sonar:
            cell_index = action - self._board_cells
            reward, terminated = self._execute_sonar(cell_index)
        else:
            reward, terminated = self._execute_fire(action)

        # Enemy move after action resolves
        if not terminated:
            self._try_enemy_move()

        obs = self._get_obs()
        info = self._get_info()
        truncated = (not terminated) and (self._step_count >= self._max_steps)
        return obs, reward, terminated, truncated, info

    def _has_adjacent_unsunk_hit(self, row, col):
        """Check if (row, col) is adjacent to a hit cell that is not sunk."""
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            r, c = row + dr, col + dc
            if 0 <= r < self.board_height and 0 <= c < self.board_width:
                if self._hits[r, c] > 0.5 and self._sunk_cells[r, c] < 0.5:
                    return True
        return False

    def _execute_fire(self, action):
        row = action // self.board_width
        col = action % self.board_width

        if self._unfired[row, col] == 0.0:
            reward = self.reward_repeat + self.reward_step
            return reward, False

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
                for sr, sc in hit_ship.coords:
                    self._sunk_cells[sr, sc] = 1.0
                ship_size = hit_ship.size
                if ship_size in self.remaining_sizes:
                    self.remaining_sizes.remove(ship_size)

                if len(self.remaining_sizes) == 0:
                    reward += self.reward_win
                    terminated = True
        else:
            reward += self.reward_miss
            self._misses[row, col] = 1.0
            self.consecutive_misses += 1

            # Adjacency bonus: reward firing next to an unsunk hit even on miss
            # (encourages "target mode" — searching around known hits)
            if self.reward_adjacency != 0.0 and self._has_adjacent_unsunk_hit(row, col):
                reward += self.reward_adjacency

        if not terminated and self._unfired.sum() == 0:
            terminated = True

        self._occupancy_dirty = True
        return reward, terminated

    def _execute_sonar(self, cell_index):
        row = cell_index // self.board_width
        col = cell_index % self.board_width

        self.sonar_remaining -= 1
        self.total_sonars += 1

        # Per RULE: sonar returns type counts, NOT per-cell positions
        type_counts = self._enemy_board.sonar_scan(row, col)
        total_ship_squares = sum(type_counts.values())

        # Count how many cells are in this diamond (for density)
        diamond_cells = []
        for dr in range(-3, 4):
            for dc in range(-3, 4):
                if abs(dr) + abs(dc) > 3:
                    continue
                r, c = row + dr, col + dc
                if self._enemy_board.in_bounds(r, c):
                    diamond_cells.append((r, c))

        n_diamond = len(diamond_cells)
        density = total_ship_squares / n_diamond if n_diamond > 0 else 0.0

        # Per-type densities
        sub_density = type_counts.get("Submarine", 0) / n_diamond if n_diamond > 0 else 0.0
        des_density = type_counts.get("Destroyer", 0) / n_diamond if n_diamond > 0 else 0.0
        bat_density = type_counts.get("Battleship", 0) / n_diamond if n_diamond > 0 else 0.0
        car_density = type_counts.get("Carrier", 0) / n_diamond if n_diamond > 0 else 0.0

        # Store scan history for MC solver constraints
        self._sonar_history.append((row, col, dict(type_counts)))

        # Count new information: cells in diamond not previously scanned
        new_unknown_cells = 0
        for r, c in diamond_cells:
            if self._sonar_scanned[r, c] < 0.5 and self._unfired[r, c] > 0.5:
                new_unknown_cells += 1
            self._sonar_scanned[r, c] = 1.0
            # Fill density for the entire diamond (latest scan overwrites)
            self._sonar_density[r, c] = density
            self._sonar_sub[r, c] = sub_density
            self._sonar_des[r, c] = des_density
            self._sonar_bat[r, c] = bat_density
            self._sonar_car[r, c] = car_density

        # Reward: base sonar cost + bonus proportional to ship squares found
        # + optional information-gain bonus (new_unknown_cells * density)
        # This rewards scanning uncharted high-value regions rather than
        # re-scanning known areas or wasting sonar on empty zones.
        reward = self.reward_step + self.reward_sonar
        reward += total_ship_squares * self.reward_sonar_ship
        if self.reward_sonar_info_gain != 0.0:
            reward += new_unknown_cells * density * self.reward_sonar_info_gain
        return reward, False

    def _try_enemy_move(self):
        """Attempt an enemy ship move with configured probability."""
        if self.enemy_move_remaining <= 0:
            return
        if self.np_random.random() >= self.enemy_move_prob:
            return

        # Pick a random surviving (non-sunk) ship
        surviving = [s for s in self._enemy_board.ships if not s.is_sunk()]
        if not surviving:
            return

        ship_idx = int(self.np_random.integers(0, len(surviving)))
        ship = surviving[ship_idx]

        orientations_for = {
            "Submarine": ["V", "H"],
            "Destroyer": ["V", "H"],
            "Battleship": ["U", "R", "D", "L"],
            "Carrier": ["U", "R", "D", "L"],
        }
        orientations = orientations_for.get(ship.ship_type, ["V", "H"])

        # Try up to 50 random valid placements
        for _ in range(50):
            orient = orientations[int(self.np_random.integers(0, len(orientations)))]
            try:
                bbox_rows, bbox_cols = get_ship_bounding_box(ship.ship_type, orient)
            except (ValueError, KeyError):
                continue

            max_r = self.board_height - bbox_rows
            max_c = self.board_width - bbox_cols
            if max_r < 0 or max_c < 0:
                continue

            new_row = int(self.np_random.integers(0, max_r + 1))
            new_col = int(self.np_random.integers(0, max_c + 1))

            new_ship = self._enemy_board.move_ship(ship, new_row, new_col, orient)
            if new_ship is not None:
                self.enemy_move_remaining -= 1
                # Fix: re-enable firing at cells where ships now sit
                # but were previously missed. Per RULE, the agent's
                # display doesn't change (miss markers stay), but the
                # action mask must allow re-firing so ships are reachable.
                for r, c in new_ship.coords:
                    if self._misses[r, c] > 0.5:
                        self._unfired[r, c] = 1.0
                        self._misses[r, c] = 0.0
                self._occupancy_dirty = True
                return

    def render(self):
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
                elif self._sonar_scanned[r, c]:
                    cells.append(_SYM_SONAR)
                else:
                    cells.append(_SYM_UNFIRED)
            rows.append(f"{row_labels[r]} " + " ".join(cells))

        return "\n".join(rows)

    def close(self):
        pass

    def action_masks(self):
        fire_mask = self._unfired.flatten().astype(bool)
        if self.fire_only:
            return fire_mask
        if self.sonar_remaining > 0:
            sonar_mask = np.ones(self._board_cells, dtype=bool)
        else:
            sonar_mask = np.zeros(self._board_cells, dtype=bool)
        return np.concatenate([fire_mask, sonar_mask])

    def _get_occupancy(self):
        if self._occupancy_dirty:
            self._occupancy_cache = compute_occupancy_map(
                self.board_height,
                self.board_width,
                self.remaining_sizes,
                self._misses,
                self._sunk_cells,
                self._unfired,
            )
            self._occupancy_dirty = False
        return self._occupancy_cache

    def _get_obs(self):
        sub_frac = sum(1 for s in self.remaining_sizes if s == 2) / 2.0
        dest_frac = sum(1 for s in self.remaining_sizes if s == 3) / 3.0
        battle_frac = sum(1 for s in self.remaining_sizes if s == 4) / 3.0
        carrier_frac = sum(1 for s in self.remaining_sizes if s == 7) / 2.0

        h, w = self.board_height, self.board_width
        channels = [
            self._hits,                                          # 0
            self._misses,                                        # 1
            self._unfired,                                       # 2
            self._sunk_cells,                                    # 3
            self._sonar_scanned,                                 # 4
            self._sonar_density,                                 # 5
            np.full((h, w), sub_frac, dtype=np.float32),         # 6
            np.full((h, w), dest_frac, dtype=np.float32),        # 7
            np.full((h, w), battle_frac, dtype=np.float32),      # 8
            np.full((h, w), carrier_frac, dtype=np.float32),     # 9
            self._get_occupancy(),                               # 10
        ]
        if not self._legacy_obs:
            channels.extend([
                self._sonar_sub,                                 # 11
                self._sonar_des,                                 # 12
                self._sonar_bat,                                 # 13
                self._sonar_car,                                 # 14
            ])
        obs = np.stack(channels, axis=0).astype(np.float32)
        return obs

    def _get_info(self):
        return {
            "total_shots": self.total_shots,
            "total_sonars": self.total_sonars,
            "ships_remaining": len(self.remaining_sizes),
            "remaining_sizes": list(self.remaining_sizes),
            "sonar_remaining": self.sonar_remaining,
            "enemy_move_remaining": self.enemy_move_remaining,
            "sonar_history": list(self._sonar_history),
        }
