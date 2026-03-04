from __future__ import annotations

from collections import deque

import numpy as np


class HeuristicAgent:
    _INITIAL_REMAINING_SIZES = [2, 2, 3, 3, 3, 4, 4, 4, 7, 7]

    def __init__(self, board_height=20, board_width=10):
        self.board_height = board_height
        self.board_width = board_width
        self.board_cells = board_height * board_width
        self.reset()

    def reset(self):
        self.fired = set()
        self.active_hits = {}
        self.target_queue = deque()
        self.mode = "SEARCH"
        self.remaining_sizes = list(self._INITIAL_REMAINING_SIZES)
        self.sunk_coords = set()
        self.sonar_zero = set()
        self.consecutive_misses = 0
        self.sonar_remaining = 3
        self._next_ship_id = 0

    def act(self, obs, rng):
        # Check if sonar should be used
        if self._should_use_sonar(obs):
            return self._pick_sonar_action(obs)

        if self.mode == "TARGET" and self.active_hits:
            coord = self._pick_target_shot(obs)
        else:
            self.mode = "SEARCH"
            coord = self._pick_search_shot(obs)

        row, col = coord
        return row * self.board_width + col

    def update(self, action, obs, reward, info):
        action = int(action)

        if action >= self.board_cells:
            self._update_sonar_info(obs)
            return

        row, col = divmod(action, self.board_width)
        coord = (row, col)
        self.fired.add(coord)

        self._update_sonar_info(obs)

        hit_channel = obs[0]
        sunk_channel = obs[3]

        if hit_channel[row, col] > 0.5:
            self.consecutive_misses = 0
            assigned_id = None
            for ship_id, hits in self.active_hits.items():
                for hr, hc in hits:
                    if abs(hr - row) + abs(hc - col) <= 2:
                        assigned_id = ship_id
                        break
                if assigned_id is not None:
                    break

            if assigned_id is None:
                assigned_id = self._next_ship_id
                self._next_ship_id += 1
                self.active_hits[assigned_id] = []

            if coord not in self.active_hits[assigned_id]:
                self.active_hits[assigned_id].append(coord)

            sunk_ids_to_remove = []
            for ship_id, hits in self.active_hits.items():
                if hits and all(sunk_channel[r, c] > 0.5 for r, c in hits):
                    sunk_ids_to_remove.append(ship_id)

            for ship_id in sunk_ids_to_remove:
                hits = self.active_hits.pop(ship_id)
                self.sunk_coords.update(hits)
                if hits and self.remaining_sizes:
                    n = len(hits)
                    best_size = min(self.remaining_sizes, key=lambda s: abs(s - n))
                    self.remaining_sizes.remove(best_size)

            self.target_queue.clear()
            if self.active_hits:
                self.mode = "TARGET"
                self._regenerate_queue()
            else:
                self.mode = "SEARCH"
        else:
            # This shot was a miss.
            self.consecutive_misses += 1

            if self.mode == "TARGET":
                ids_to_remove = []
                for ship_id, hits in self.active_hits.items():
                    if self._check_adjacent_explored(hits):
                        ids_to_remove.append(ship_id)

                for ship_id in ids_to_remove:
                    self.active_hits.pop(ship_id)

                if not self.active_hits:
                    self.target_queue.clear()
                    self.mode = "SEARCH"
                else:
                    self._regenerate_queue()

    def _update_sonar_info(self, obs):
        sonar_empty_channel = obs[5]
        for r in range(self.board_height):
            for c in range(self.board_width):
                if sonar_empty_channel[r, c] > 0.5:
                    self.sonar_zero.add((r, c))

    def _should_use_sonar(self, obs):
        return (
            self.sonar_remaining > 0
            and self.consecutive_misses >= 8
            and len(self.remaining_sizes) <= 4
        )

    def _pick_sonar_action(self, obs):
        best_center = None
        best_unfired = 0

        for r in range(self.board_height):
            for c in range(self.board_width):
                unfired_count = self._count_diamond_unfired(obs, r, c, radius=3)
                if unfired_count > 5 and unfired_count > best_unfired:
                    best_unfired = unfired_count
                    best_center = (r, c)

        if best_center is None:
            # Fallback: don't use sonar, pick a fire action instead
            if self.mode == "TARGET" and self.active_hits:
                coord = self._pick_target_shot(obs)
            else:
                coord = self._pick_search_shot(obs)
            row, col = coord
            return row * self.board_width + col

        self.sonar_remaining -= 1
        cr, cc = best_center
        return self.board_cells + cr * self.board_width + cc

    def _count_diamond_unfired(self, obs, cr, cc, radius):
        count = 0
        unfired_channel = obs[2]
        for r in range(max(0, cr - radius), min(self.board_height, cr + radius + 1)):
            for c in range(max(0, cc - radius), min(self.board_width, cc + radius + 1)):
                if abs(r - cr) + abs(c - cc) <= radius:
                    if unfired_channel[r, c] > 0.5:
                        count += 1
        return count

    # Search-mode shot selection
    def _pick_search_shot(self, obs):
        miss_set = self._build_miss_set(obs)
        prob = self._compute_prob_map(miss_set)

        min_ship_size = min(self.remaining_sizes) if self.remaining_sizes else 1

        # Pass 1: parity-filtered best cell.
        best_coord = None
        best_prob = -1

        for r in range(self.board_height):
            for c in range(self.board_width):
                if (r, c) in self.fired:
                    continue
                if (r + c) % min_ship_size != 0:
                    continue
                if prob[r, c] > best_prob:
                    best_prob = prob[r, c]
                    best_coord = (r, c)

        if best_coord is not None:
            return best_coord

        # Pass 2: no parity filter (fallback).
        best_prob = -1
        for r in range(self.board_height):
            for c in range(self.board_width):
                if (r, c) in self.fired:
                    continue
                if prob[r, c] > best_prob:
                    best_prob = prob[r, c]
                    best_coord = (r, c)

        if best_coord is not None:
            return best_coord

        # Last resort: first unfired cell.
        for r in range(self.board_height):
            for c in range(self.board_width):
                if (r, c) not in self.fired:
                    return (r, c)

        return (0, 0)

    def _build_miss_set(self, obs):
        miss_set = set()
        miss_channel = obs[1]
        for r in range(self.board_height):
            for c in range(self.board_width):
                if miss_channel[r, c] > 0.5:
                    miss_set.add((r, c))
        return miss_set

    def _can_place_line(self, sr, sc, dr, dc, size, miss_set):
        for i in range(size):
            r = sr + i * dr
            c = sc + i * dc
            if not self._in_bounds(r, c):
                return False
            coord = (r, c)
            if coord in self.sunk_coords:
                return False
            if coord in self.sonar_zero:
                return False
            if coord in miss_set:
                return False
        return True

    def _compute_prob_map(self, miss_set):
        prob = np.zeros((self.board_height, self.board_width), dtype=np.int64)

        for size in self.remaining_sizes:
            for r in range(self.board_height):
                for c in range(self.board_width):
                    # Horizontal placement (dr=0, dc=1)
                    if self._can_place_line(r, c, 0, 1, size, miss_set):
                        for i in range(size):
                            if (r, c + i) not in self.fired:
                                prob[r, c + i] += 1
                    # Vertical placement (dr=1, dc=0)
                    if self._can_place_line(r, c, 1, 0, size, miss_set):
                        for i in range(size):
                            if (r + i, c) not in self.fired:
                                prob[r + i, c] += 1

        return prob

    def _pick_target_shot(self, obs):
        while self.target_queue:
            candidate = self.target_queue.popleft()
            r, c = candidate
            if candidate not in self.fired and self._in_bounds(r, c):
                return candidate

        if self.active_hits:
            self._regenerate_queue()
            while self.target_queue:
                candidate = self.target_queue.popleft()
                r, c = candidate
                if candidate not in self.fired and self._in_bounds(r, c):
                    return candidate

        self.mode = "SEARCH"
        return self._pick_search_shot(obs)

    def _regenerate_queue(self):
        self.target_queue.clear()
        for hits in self.active_hits.values():
            if not hits:
                continue
            if len(hits) == 1:
                self._add_adjacent_targets(hits[0])
            else:
                self._collinear_targets(hits)

    def _collinear_targets(self, hits):
        first_r, first_c = hits[0]
        same_row = all(r == first_r for r, _ in hits)
        same_col = all(c == first_c for _, c in hits)

        rows = [r for r, _ in hits]
        cols = [c for _, c in hits]
        min_row, max_row = min(rows), max(rows)
        min_col, max_col = min(cols), max(cols)

        if same_row:
            self._enqueue_valid(first_r, min_col - 1, front=True)
            self._enqueue_valid(first_r, max_col + 1, front=True)
            return

        if same_col:
            self._enqueue_valid(min_row - 1, first_c, front=True)
            self._enqueue_valid(max_row + 1, first_c, front=True)
            return

        # Non-collinear: add all adjacent cells of each hit.
        for r, c in hits:
            self._add_adjacent_targets((r, c))

    def _add_adjacent_targets(self, hit):
        """Enqueue the four cardinal neighbours of *hit* to the BACK of the queue."""
        r, c = hit
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            self._enqueue_valid(r + dr, c + dc, front=False)

    def _enqueue_valid(self, r, c, *, front=False):
        coord = (r, c)
        if not self._in_bounds(r, c):
            return
        if coord in self.fired:
            return
        if coord in self.target_queue:
            return
        if front:
            self.target_queue.appendleft(coord)
        else:
            self.target_queue.append(coord)

    def _check_adjacent_explored(self, hits):
        for r, c in hits:
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if self._in_bounds(nr, nc) and (nr, nc) not in self.fired:
                    return False
        return True

    def _in_bounds(self, r, c):
        return 0 <= r < self.board_height and 0 <= c < self.board_width
