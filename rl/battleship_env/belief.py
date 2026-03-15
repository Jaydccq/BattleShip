from __future__ import annotations

import numpy as np

from battleship_env.ship_shapes import (
    SHIP_TYPES,
    get_ship_coords,
    get_ship_bounding_box,
)

# Size-to-type mapping for occupancy computation
_SIZE_TO_TYPE = {
    2: "Submarine",
    3: "Destroyer",
    4: "Battleship",
    7: "Carrier",
}


def _precompute_placements(board_height, board_width):

    placements = {}
    for ship_type, info in SHIP_TYPES.items():
        ship_placements = []
        for orient in info["orientations"]:
            try:
                bbox_r, bbox_c = get_ship_bounding_box(ship_type, orient)
            except (ValueError, KeyError):
                continue
            for r in range(board_height - bbox_r + 1):
                for c in range(board_width - bbox_c + 1):
                    coords = get_ship_coords(ship_type, r, c, orient)
                    # Verify all in-bounds (should be by bbox, but be safe)
                    if all(0 <= cr < board_height and 0 <= cc < board_width
                           for cr, cc in coords):
                        ship_placements.append(coords)
        placements[ship_type] = ship_placements
    return placements


_cached_placements = None
_cached_dims = None


def compute_occupancy_map(
    board_height: int,
    board_width: int,
    remaining_sizes: list[int],
    misses: np.ndarray,
    sunk_cells: np.ndarray,
    unfired: np.ndarray,
) -> np.ndarray:
    global _cached_placements, _cached_dims

    # Cache placements for the board dimensions (almost always 20x10)
    if _cached_dims != (board_height, board_width):
        _cached_placements = _precompute_placements(board_height, board_width)
        _cached_dims = (board_height, board_width)

    prob = np.zeros((board_height, board_width), dtype=np.float64)
    blocked = (misses > 0.5) | (sunk_cells > 0.5)
    unfired_mask = unfired > 0.5

    # Count how many of each type remain
    type_counts = {}
    for size in remaining_sizes:
        ship_type = _SIZE_TO_TYPE.get(size)
        if ship_type:
            type_counts[ship_type] = type_counts.get(ship_type, 0) + 1

    for ship_type, count in type_counts.items():
        for coords in _cached_placements[ship_type]:
            # Check if any coord is blocked
            if any(blocked[r, c] for r, c in coords):
                continue
            # Valid placement — add count to each unfired cell
            for r, c in coords:
                if unfired_mask[r, c]:
                    prob[r, c] += count

    # Normalize to [0, 1]
    max_val = prob.max()
    if max_val > 0:
        prob /= max_val

    return prob.astype(np.float32)
