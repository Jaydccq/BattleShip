from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


ORIENTATION_TURNS: Dict[str, int] = {
    "U": 0,
    "R": 1,
    "D": 2,
    "L": 3,
}


#   .b        (row 0, col 1)
#   bbb       (row 1, cols 0-2)
T_UP_SHAPE: np.ndarray = np.array(
    [
        [0, 1],
        [1, 0],
        [1, 1],
        [1, 2],
    ],
    dtype=np.int32,
)

#   C.        (row 0, col 0)
#   c.        (row 1, col 0)
#   cc        (row 2, cols 0-1)
#   cc        (row 3, cols 0-1)
#   .c        (row 4, col 1)
Z_UP_SHAPE: np.ndarray = np.array(
    [
        [0, 0],
        [1, 0],
        [2, 0],
        [2, 1],
        [3, 0],
        [3, 1],
        [4, 1],
    ],
    dtype=np.int32,
)

SHIP_TYPES: Dict[str, Dict] = {
    "Submarine": {
        "size": 2,
        "count": 2,
        "shape": "rectangle",
        "orientations": ["H", "V"],
        "_rect_wh": (1, 2),
    },
    "Destroyer": {
        "size": 3,
        "count": 3,
        "shape": "rectangle",
        "orientations": ["H", "V"],
        "_rect_wh": (1, 3),
    },
    "Battleship": {
        "size": 4,
        "count": 3,
        "shape": "T",
        "orientations": ["U", "R", "D", "L"],
        "_up_shape": T_UP_SHAPE,
    },
    "Carrier": {
        "size": 7,
        "count": 2,
        "shape": "Z",
        "orientations": ["U", "R", "D", "L"],
        "_up_shape": Z_UP_SHAPE,
    },
}

FLEET_ORDER: List[str] = (
    ["Submarine"] * 2
    + ["Destroyer"] * 3
    + ["Battleship"] * 3
    + ["Carrier"] * 2
)

INITIAL_REMAINING_SIZES: List[int] = [2, 2, 3, 3, 3, 4, 4, 4, 7, 7]


def _rotate_shape(up_shape: np.ndarray, orientation: str) -> np.ndarray:
    turns = ORIENTATION_TURNS[orientation.upper()]
    rotated = up_shape.copy().astype(np.int32)

    for _ in range(turns):
        new_rotated = np.empty_like(rotated)
        new_rotated[:, 0] = rotated[:, 1]
        new_rotated[:, 1] = -rotated[:, 0]
        rotated = new_rotated

    rotated[:, 0] -= rotated[:, 0].min()
    rotated[:, 1] -= rotated[:, 1].min()

    return rotated


def _rect_coords(row: int, col: int, width: int, height: int) -> List[Tuple[int, int]]:
    return [(row + r, col + c) for r in range(height) for c in range(width)]


def get_ship_coords(ship_type: str,row: int,col: int,orientation: str,) -> List[Tuple[int, int]]:
    info = SHIP_TYPES[ship_type]
    shape = info["shape"]
    o = orientation.upper()

    if shape == "rectangle":
        valid = {"H", "V"}
        if o not in valid:
            raise ValueError(
                f"Invalid orientation '{orientation}' for {ship_type}. "
                f"Expected one of {valid}."
            )
        w, h = info["_rect_wh"]
        if o == "H":
            width, height = h, w
        else:
            width, height = w, h
        return _rect_coords(row, col, width, height)

    else:
        valid = {"U", "R", "D", "L"}
        if o not in valid:
            raise ValueError(
                f"Invalid orientation '{orientation}' for {ship_type}. "
                f"Expected one of {valid}."
            )
        up_shape: np.ndarray = info["_up_shape"]
        rotated = _rotate_shape(up_shape, o)
        return [(row + int(r), col + int(c)) for r, c in rotated]


def get_ship_bounding_box(ship_type: str,orientation: str,) -> Tuple[int, int]:
    coords = get_ship_coords(ship_type, 0, 0, orientation)
    max_row = max(r for r, c in coords)
    max_col = max(c for r, c in coords)
    return (max_row + 1, max_col + 1)
