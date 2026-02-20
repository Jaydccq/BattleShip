from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from battleship_env.ship_shapes import (
    FLEET_ORDER,
    SHIP_TYPES,
    get_ship_bounding_box,
    get_ship_coords,
)


class Ship:

    def __init__(
        self,
        ship_type: str,
        coords: List[Tuple[int, int]],
        ship_id: int,
    ) -> None:
        self.ship_type: str = ship_type
        self.coords: List[Tuple[int, int]] = list(coords)
        self.hits: Set[Tuple[int, int]] = set()
        self.ship_id: int = ship_id

    @property
    def size(self) -> int:
        return len(self.coords)

    def occupies(self, row: int, col: int) -> bool:
        return (row, col) in self._coord_set

    @property
    def _coord_set(self) -> Set[Tuple[int, int]]:

        try:
            return self.__coord_set
        except AttributeError:
            self.__coord_set: Set[Tuple[int, int]] = set(self.coords)
            return self.__coord_set

    def is_hit_at(self, row: int, col: int) -> bool:
        return (row, col) in self.hits

    def record_hit(self, row: int, col: int) -> None:
        if not self.occupies(row, col):
            raise ValueError(
                f"Coordinate ({row}, {col}) is not part of ship {self.ship_id!r}."
            )
        self.hits.add((row, col))

    def is_sunk(self) -> bool:
        return len(self.hits) == self.size

    def hp(self) -> int:
        return self.size - len(self.hits)

    def __repr__(self) -> str:
        return (
            f"Ship(id={self.ship_id}, type={self.ship_type!r}, "
            f"size={self.size}, hp={self.hp()})"
        )


class Board:
    def __init__(self, width: int = 10, height: int = 20) -> None:
        if width <= 0:
            raise ValueError(f"Board width must be positive, got {width}.")
        if height <= 0:
            raise ValueError(f"Board height must be positive, got {height}.")

        self.width: int = width
        self.height: int = height
        self.ships: List[Ship] = []
        self.next_ship_id: int = 0
        self.enemy_hits: Dict[Tuple[int, int], str] = {}
        self.enemy_misses: Set[Tuple[int, int]] = set()

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.height and 0 <= col < self.width

    def get_ship_at(self, row: int, col: int) -> Optional[Ship]:
        for ship in self.ships:
            if ship.occupies(row, col):
                return ship
        return None


    def try_place_ship(
        self,
        ship_type: str,
        row: int,
        col: int,
        orientation: str,
    ) -> Optional[Ship]:

        try:
            coords = get_ship_coords(ship_type, row, col, orientation)
        except (ValueError, KeyError):
            return None

        for r, c in coords:
            if not self.in_bounds(r, c):
                return None

        for r, c in coords:
            if self.get_ship_at(r, c) is not None:
                return None

        ship = Ship(ship_type, coords, self.next_ship_id)
        self.next_ship_id += 1
        self.ships.append(ship)
        return ship

    def remove_ship(self, ship: Ship) -> bool:
        try:
            self.ships.remove(ship)
            return True
        except ValueError:
            return False

    def fire_at(self, row: int, col: int) -> Tuple[Optional[Ship], bool]:

        ship = self.get_ship_at(row, col)
        if ship is not None:
            if not ship.is_hit_at(row, col):
                ship.record_hit(row, col)
                self.enemy_hits[(row, col)] = ship.ship_type
                self.enemy_misses.discard((row, col))
            return ship, ship.is_sunk()

        if (row, col) not in self.enemy_hits:
            self.enemy_misses.add((row, col))
        return None, False

    def all_sunk(self) -> bool:
        return all(ship.is_sunk() for ship in self.ships)

    def sonar_scan(
        self, center_row: int, center_col: int
    ) -> Dict[str, int]:
        counts: Dict[str, int] = {t: 0 for t in SHIP_TYPES}

        for dr in range(-3, 4):
            for dc in range(-3, 4):
                if abs(dr) + abs(dc) > 3:
                    continue
                r, c = center_row + dr, center_col + dc
                if not self.in_bounds(r, c):
                    continue
                ship = self.get_ship_at(r, c)
                if ship is not None and ship.ship_type in counts:
                    counts[ship.ship_type] += 1

        return counts

    def place_fleet_random(self, rng: np.random.Generator) -> bool:
        orientations_for: Dict[str, List[str]] = {
            "Submarine": ["V", "H"],
            "Destroyer": ["V", "H"],
            "Battleship": ["U", "R", "D", "L"],
            "Carrier": ["U", "R", "D", "L"],
        }

        for ship_type in FLEET_ORDER:
            valid_placements: List[Tuple[int, int, str]] = []

            orientations = orientations_for.get(ship_type, ["V", "H"])
            for orientation in orientations:
                try:
                    bbox_rows, bbox_cols = get_ship_bounding_box(
                        ship_type, orientation
                    )
                except (ValueError, KeyError):
                    continue

                for r in range(self.height - bbox_rows + 1):
                    for c in range(self.width - bbox_cols + 1):
                        coords = get_ship_coords(ship_type, r, c, orientation)
                        if any(
                            not self.in_bounds(cr, cc) for cr, cc in coords
                        ):
                            continue
                        if any(
                            self.get_ship_at(cr, cc) is not None
                            for cr, cc in coords
                        ):
                            continue
                        valid_placements.append((r, c, orientation))

            if not valid_placements:
                return False

            idx = int(rng.integers(0, len(valid_placements)))
            r, c, orientation = valid_placements[idx]
            placed = self.try_place_ship(ship_type, r, c, orientation)
            if placed is None:
                return False

        return True

    def get_ship_grid(self) -> np.ndarray:
        grid = np.zeros((self.height, self.width), dtype=np.int32)
        for ship in self.ships:
            for r, c in ship.coords:
                grid[r, c] = ship.ship_id + 1
        return grid

    def move_ship(
        self,
        ship: Ship,
        new_row: int,
        new_col: int,
        new_orientation: str,
    ) -> Optional[Ship]:
        hit_indices: List[bool] = [
            ship.is_hit_at(r, c) for r, c in ship.coords
        ]

        ship_type = ship.ship_type
        self.remove_ship(ship)

        new_ship = self.try_place_ship(ship_type, new_row, new_col, new_orientation)
        if new_ship is None:
            self.ships.append(ship)
            return None

        for idx, was_hit in enumerate(hit_indices):
            if was_hit and idx < len(new_ship.coords):
                r, c = new_ship.coords[idx]
                new_ship.hits.add((r, c))
                self.enemy_hits[(r, c)] = new_ship.ship_type

        return new_ship

    def __repr__(self) -> str:
        return (
            f"Board(width={self.width}, height={self.height}, "
            f"ships={len(self.ships)})"
        )
