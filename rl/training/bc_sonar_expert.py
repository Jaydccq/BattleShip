"""
Sonar-smart expert for BC pre-training.

Uses sonar-constrained occupancy: when sonar reveals density=0 in a diamond,
all cells are treated as blocked. This + dynamic sonar placement achieves
~109 mean shots (vs 114 for fire-only occupancy expert).
"""
from __future__ import annotations

import numpy as np

from battleship_env.belief import compute_occupancy_map


def _pick_sonar_center(raw):
    """Pick sonar center that maximizes unfired+unscanned cell coverage."""
    h, w = raw.board_height, raw.board_width
    best_center = None
    best_score = -1
    for r in range(h):
        for c in range(w):
            score = 0
            for dr in range(-3, 4):
                for dc in range(-3, 4):
                    if abs(dr) + abs(dc) > 3:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        if raw._unfired[nr, nc] > 0.5 and raw._sonar_scanned[nr, nc] < 0.5:
                            score += 1
            if score > best_score:
                best_score = score
                best_center = (r, c)
    return best_center


def _sonar_constrained_occupancy(raw):
    """Compute occupancy with sonar-zero areas treated as blocked."""
    h, w = raw.board_height, raw.board_width
    augmented_misses = raw._misses.copy()
    scanned = raw._sonar_scanned > 0.5
    zero_density = raw._sonar_density < 0.001
    sonar_blocked = scanned & zero_density & (raw._unfired > 0.5)
    augmented_misses[sonar_blocked] = 1.0
    return compute_occupancy_map(
        h, w, raw.remaining_sizes,
        augmented_misses, raw._sunk_cells, raw._unfired,
    )


def expert_action_sonar(env, sonar_used, epsilon=0.0):
    """
    Sonar-smart three-phase expert:
    Phase 0 (sonar_used < 3): Use sonar at dynamically chosen spread-out positions
    Phase 1 (hunt): occupancy-guided search with sonar constraints
    Phase 2 (target): fire adjacent to unsunk hits with collinear extension
    """
    import random

    raw = env.unwrapped
    h, w = raw.board_height, raw.board_width
    board_cells = h * w
    unfired = raw._unfired.flatten().astype(bool)

    # Phase 0: Use sonar (first 3 actions)
    if sonar_used < 3 and raw.sonar_remaining > 0:
        center = _pick_sonar_center(raw)
        if center:
            cr, cc = center
            return board_cells + cr * w + cc

    # Phase 2: Target mode (unsunk hits exist) — deterministic, no epsilon
    unsunk_hits = (raw._hits > 0.5) & (raw._sunk_cells < 0.5)
    if unsunk_hits.any():
        candidate_scores = np.zeros(h * w, dtype=np.float32)
        hit_rows, hit_cols = np.where(unsunk_hits)
        hit_set = set(zip(hit_rows.tolist(), hit_cols.tolist()))
        for r, c in zip(hit_rows, hit_cols):
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and unfired[nr * w + nc]:
                    candidate_scores[nr * w + nc] += 1.0
                    # Collinear extension bonus
                    opp_r, opp_c = r - dr, c - dc
                    if (opp_r, opp_c) in hit_set:
                        candidate_scores[nr * w + nc] += 3.0
        if candidate_scores.max() > 0:
            return int(np.argmax(candidate_scores))
        # Fallback to sonar-constrained occupancy
        occ = _sonar_constrained_occupancy(raw)
        occ_flat = occ.flatten()
        occ_flat[~unfired] = -1.0
        return int(np.argmax(occ_flat))

    # Phase 1: Hunt mode — sonar-constrained occupancy + density boost
    if random.random() < epsilon:
        valid = np.where(unfired)[0]
        return int(np.random.choice(valid))

    occ = _sonar_constrained_occupancy(raw)

    # Boost high-density sonar areas
    scanned = raw._sonar_scanned > 0.5
    high_density = scanned & (raw._sonar_density >= 0.001)
    if high_density.any():
        occ[high_density] *= (1.0 + raw._sonar_density[high_density] * 10.0)

    occ_flat = occ.flatten()
    occ_flat[~unfired] = -1.0
    return int(np.argmax(occ_flat))
