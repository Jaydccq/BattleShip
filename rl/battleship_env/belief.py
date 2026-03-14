from __future__ import annotations

import numpy as np


def compute_occupancy_map(
    board_height: int,
    board_width: int,
    remaining_sizes: list[int],
    misses: np.ndarray,
    sunk_cells: np.ndarray,
    unfired: np.ndarray,
) -> np.ndarray:

    prob = np.zeros((board_height, board_width), dtype=np.float64)
    blocked = (misses > 0.5) | (sunk_cells > 0.5)
    unfired_mask = unfired > 0.5

    for size in remaining_sizes:
        if size <= board_width:
            for r in range(board_height):
                for c in range(board_width - size + 1):
                    if not np.any(blocked[r, c:c+size]):
                        # Add 1 to each unfired cell in this placement
                        for i in range(size):
                            if unfired_mask[r, c+i]:
                                prob[r, c+i] += 1

        # Vertical placements
        if size <= board_height:
            for r in range(board_height - size + 1):
                for c in range(board_width):
                    if not np.any(blocked[r:r+size, c]):
                        for i in range(size):
                            if unfired_mask[r+i, c]:
                                prob[r+i, c] += 1

    # Normalize to [0, 1]
    max_val = prob.max()
    if max_val > 0:
        prob /= max_val

    return prob.astype(np.float32)
