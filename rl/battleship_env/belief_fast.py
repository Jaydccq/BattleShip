"""
Vectorized occupancy map computation — replaces the Python-loop version.

Key optimization: pre-convert all ship placements to numpy arrays of flat
indices, then use vectorized blocked-checking and np.add.at for accumulation.
Eliminates all Python loops in the hot path.
"""
from __future__ import annotations

import numpy as np

from battleship_env.ship_shapes import (
    SHIP_TYPES,
    get_ship_coords,
    get_ship_bounding_box,
)

_SIZE_TO_TYPE = {
    2: "Submarine",
    3: "Destroyer",
    4: "Battleship",
    7: "Carrier",
}


def _precompute_placements_np(board_height, board_width):
    """Pre-compute placements as numpy arrays of flat indices.

    Returns dict: ship_type -> (n_placements, ship_size) int32 array of flat indices.
    """
    result = {}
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
                    if all(0 <= cr < board_height and 0 <= cc < board_width
                           for cr, cc in coords):
                        flat = [cr * board_width + cc for cr, cc in coords]
                        ship_placements.append(flat)
        if ship_placements:
            result[ship_type] = np.array(ship_placements, dtype=np.int32)
    return result


_cached_np = None
_cached_np_dims = None


def compute_occupancy_map(
    board_height: int,
    board_width: int,
    remaining_sizes: list[int],
    misses: np.ndarray,
    sunk_cells: np.ndarray,
    unfired: np.ndarray,
) -> np.ndarray:
    """Vectorized occupancy map computation.

    For each remaining ship type, checks all pre-computed placements against
    blocked cells using numpy broadcasting, then accumulates counts via
    np.add.at. ~10-30x faster than the Python-loop version.
    """
    global _cached_np, _cached_np_dims

    if _cached_np_dims != (board_height, board_width):
        _cached_np = _precompute_placements_np(board_height, board_width)
        _cached_np_dims = (board_height, board_width)

    n_cells = board_height * board_width
    prob = np.zeros(n_cells, dtype=np.float64)
    blocked_flat = ((misses > 0.5) | (sunk_cells > 0.5)).ravel()
    unfired_flat = (unfired > 0.5).ravel()

    # Count how many of each type remain
    type_counts = {}
    for size in remaining_sizes:
        ship_type = _SIZE_TO_TYPE.get(size)
        if ship_type:
            type_counts[ship_type] = type_counts.get(ship_type, 0) + 1

    for ship_type, count in type_counts.items():
        placements = _cached_np.get(ship_type)
        if placements is None:
            continue

        # placements: (n_placements, ship_size) — flat indices
        # Check which placements are valid (no blocked cell)
        # blocked_at_placement: (n_placements, ship_size) bool
        blocked_at = blocked_flat[placements]  # vectorized gather
        valid_mask = ~blocked_at.any(axis=1)   # (n_placements,) — True if all cells unblocked

        # Get valid placements only
        valid_placements = placements[valid_mask]  # (n_valid, ship_size)

        if len(valid_placements) == 0:
            continue

        # Only accumulate to unfired cells
        # Flatten valid placements and filter by unfired
        flat_indices = valid_placements.ravel()  # (n_valid * ship_size,)
        is_unfired = unfired_flat[flat_indices]   # bool mask

        # Accumulate: add count for each unfired cell in valid placements
        np.add.at(prob, flat_indices[is_unfired], count)

    # Normalize to [0, 1]
    max_val = prob.max()
    if max_val > 0:
        prob /= max_val

    return prob.reshape(board_height, board_width).astype(np.float32)
