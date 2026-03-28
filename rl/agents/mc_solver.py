"""Monte Carlo probability-heatmap Battleship solver.

Samples N valid fleet configurations consistent with all observed
constraints (misses, unsunk hits, sunk cells, sonar-zero regions) and
builds a probability heatmap H(r,c) = fraction of samples covering each
cell.  Fires at the unknown cell with the highest probability.

Search mode (no unsunk hits): uses fast analytical heatmap that counts
all valid placements per cell, with parity-based deprioritisation.

Hunt mode (unsunk hits exist): uses Monte Carlo fleet sampling where
hit-covering placements are prioritised so the heatmap naturally
concentrates around hit clusters, plus directional bonuses from hit
clustering analysis.

Sonar: uses information-gain estimation (heatmap-weighted coverage)
to pick scan centres that resolve the most uncertainty.
"""
from __future__ import annotations

import sys
import os
import time
from collections import defaultdict

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_RL_ROOT = os.path.dirname(_THIS_DIR)
if _RL_ROOT not in sys.path:
    sys.path.insert(0, _RL_ROOT)

from battleship_env.ship_shapes import (
    SHIP_TYPES,
    get_ship_coords,
    get_ship_bounding_box,
)

# ---------------------------------------------------------------------------
# Observation channel indices
# ---------------------------------------------------------------------------
CH_HITS = 0
CH_MISSES = 1
CH_UNFIRED = 2
CH_SUNK = 3
CH_SONAR_SCANNED = 4
CH_SONAR_DENSITY = 5
CH_REMAIN_SUB = 6
CH_REMAIN_DEST = 7
CH_REMAIN_BATTLE = 8
CH_REMAIN_CARRIER = 9
CH_OCCUPANCY = 10
CH_SONAR_SUB = 11
CH_SONAR_DES = 12
CH_SONAR_BAT = 13
CH_SONAR_CAR = 14

_TYPE_REMAIN_CH = {
    "Submarine": CH_REMAIN_SUB,
    "Destroyer": CH_REMAIN_DEST,
    "Battleship": CH_REMAIN_BATTLE,
    "Carrier": CH_REMAIN_CARRIER,
}
_TYPE_SONAR_CH = {
    "Submarine": CH_SONAR_SUB,
    "Destroyer": CH_SONAR_DES,
    "Battleship": CH_SONAR_BAT,
    "Carrier": CH_SONAR_CAR,
}
_TYPE_MAX_COUNT = {
    "Submarine": 2, "Destroyer": 3, "Battleship": 3, "Carrier": 2,
}

# ---------------------------------------------------------------------------
# Pre-computation helpers
# ---------------------------------------------------------------------------

def _precompute_placements(H, W):
    """For each ship type, return list of (flat_tuple, flat_frozenset).

    flat_tuple : tuple[int, ...] of flat cell indices (row * W + col).
    flat_frozenset : frozenset of the same indices for O(1) overlap tests.
    """
    result: dict[str, list[tuple[tuple[int, ...], frozenset[int]]]] = {}
    for stype, info in SHIP_TYPES.items():
        plist: list[tuple[tuple[int, ...], frozenset[int]]] = []
        for orient in info["orientations"]:
            try:
                bbox_r, bbox_c = get_ship_bounding_box(stype, orient)
            except (ValueError, KeyError):
                continue
            for r in range(H - bbox_r + 1):
                for c in range(W - bbox_c + 1):
                    coords = get_ship_coords(stype, r, c, orient)
                    flat = tuple(rr * W + cc for rr, cc in coords)
                    plist.append((flat, frozenset(flat)))
        result[stype] = plist
    return result


def _precompute_numpy_placements(H, W):
    """For each ship type, return ndarray of shape (n_placements, ship_size)
    with flat cell indices.  Used for fast analytical heatmap computation."""
    result: dict[str, np.ndarray] = {}
    for stype, info in SHIP_TYPES.items():
        rows = []
        for orient in info["orientations"]:
            try:
                bbox_r, bbox_c = get_ship_bounding_box(stype, orient)
            except (ValueError, KeyError):
                continue
            for r in range(H - bbox_r + 1):
                for c in range(W - bbox_c + 1):
                    coords = get_ship_coords(stype, r, c, orient)
                    rows.append([rr * W + cc for rr, cc in coords])
        if rows:
            result[stype] = np.array(rows, dtype=np.int32)
        else:
            result[stype] = np.empty((0, info["size"]), dtype=np.int32)
    return result


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

class MCSolver:
    """Monte Carlo fleet-sampling heatmap solver for Battleship."""

    def __init__(self, board_height=20, board_width=10, n_samples=2000):
        self.H = board_height
        self.W = board_width
        self.N = board_height * board_width
        self.board_cells = self.N
        self.n_samples = n_samples

        # Two representations of placements:
        # 1. Tuple/frozenset for fast MC sampling overlap checks
        self._all_placements = _precompute_placements(board_height, board_width)
        # 2. Numpy arrays for fast analytical heatmap
        self._np_placements = _precompute_numpy_placements(board_height, board_width)

        self.reset()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self):
        """Reset internal state for a new game."""
        self._step_count = 0
        self._sonar_remaining = 3
        self._miss_near_hits = 0  # count of misses adjacent to unsunk hits

        self._blocked_set: set[int] = set()
        self._unfired_set: set[int] = set(range(self.N))
        self._unsunk_hit_set: set[int] = set()
        self._remaining: dict[str, int] = dict(_TYPE_MAX_COUNT)
        self._unfired_mask = np.ones(self.N, dtype=np.bool_)
        # Sonar type count constraints: list of (diamond_cell_set, type_counts_dict)
        self._sonar_constraints: list[tuple[frozenset[int], dict[str, int]]] = []

    def act(self, obs) -> int:
        """Return action (int) given observation array of shape (11, H, W)."""
        self._sync_from_obs(obs)

        # Sonar: use all 3 sonars in first 3 turns for maximum type info
        if self._sonar_remaining > 0 and self._step_count < 3:
            sa = self._pick_sonar(obs)
            if sa is not None:
                return sa

        heatmap = self._build_heatmap()

        # Mask fired cells and pick best
        heatmap[~self._unfired_mask] = -1.0
        return int(np.argmax(heatmap))

    def act_with_info(self, obs) -> tuple[int, dict]:
        """Return (action, info_dict) given observation array of shape (11, H, W).

        info_dict contains:
            heatmap       : np.ndarray of shape (N,) — raw fire-cell probabilities
            phase         : str — "sonar" | "search" | "hunt"
            top_k_actions : list[int] — top-10 fire action indices by heatmap value
            top_k_scores  : list[float] — corresponding heatmap scores
        """
        self._sync_from_obs(obs)

        # Sonar phase: use all 3 sonars in first 3 turns for maximum type info
        sonar_action = None
        if self._sonar_remaining > 0 and self._step_count < 3:
            sonar_action = self._pick_sonar(obs)
        if sonar_action is not None:
            sa = sonar_action
            # Build heatmap for info even when taking sonar action
            heatmap = self._build_heatmap()
            heatmap_masked = heatmap.copy()
            heatmap_masked[~self._unfired_mask] = -1.0
            top_k = min(10, int(self._unfired_mask.sum()))
            top_indices = np.argsort(heatmap_masked)[::-1][:top_k]
            top_k_actions = top_indices.tolist()
            top_k_scores = heatmap_masked[top_indices].tolist()
            # Pad to length 10
            while len(top_k_actions) < 10:
                top_k_actions.append(0)
                top_k_scores.append(0.0)
            info = {
                "heatmap": heatmap,
                "phase": "sonar",
                "top_k_actions": top_k_actions,
                "top_k_scores": top_k_scores,
            }
            return sa, info

        heatmap = self._build_heatmap()
        has_hits = len(self._unsunk_hit_set) > 0
        phase = "hunt" if has_hits else "search"

        heatmap_masked = heatmap.copy()
        heatmap_masked[~self._unfired_mask] = -1.0
        action = int(np.argmax(heatmap_masked))

        top_k = min(10, int(self._unfired_mask.sum()))
        top_indices = np.argsort(heatmap_masked)[::-1][:top_k]
        top_k_actions = top_indices.tolist()
        top_k_scores = heatmap_masked[top_indices].tolist()
        # Pad to length 10
        while len(top_k_actions) < 10:
            top_k_actions.append(0)
            top_k_scores.append(0.0)

        info = {
            "heatmap": heatmap,
            "phase": phase,
            "top_k_actions": top_k_actions,
            "top_k_scores": top_k_scores,
        }
        return action, info

    def update(self, action, obs, reward, info):
        """Update internal state after action."""
        action = int(action)
        self._step_count += 1
        if action >= self.N:
            self._sonar_remaining -= 1
        self._sync_from_obs(obs)

    # ------------------------------------------------------------------
    # State sync
    # ------------------------------------------------------------------

    def _sync_from_obs(self, obs):
        """Synchronize internal state from the observation tensor."""
        hit   = obs[CH_HITS].ravel()
        miss  = obs[CH_MISSES].ravel()
        sunk  = obs[CH_SUNK].ravel()
        unfrd = obs[CH_UNFIRED].ravel()

        blocked_mask = (miss > 0.5) | (sunk > 0.5)
        unfired_mask = unfrd > 0.5
        unsunk_hit_mask = (hit > 0.5) & (sunk < 0.5)

        # Sonar constraint: cells in scanned diamonds with density=0
        # cannot contain any ship cell, so treat them as blocked for
        # placement filtering (but don't fire at them -- they're already
        # known empty).
        sonar_scanned = obs[CH_SONAR_SCANNED].ravel() > 0.5
        sonar_density = obs[CH_SONAR_DENSITY].ravel()
        sonar_zero = sonar_scanned & (sonar_density < 0.001)
        blocked_mask |= sonar_zero
        self._obs_sonar_scanned = sonar_scanned

        self._blocked_set = set(np.where(blocked_mask)[0].tolist())
        self._unfired_set = set(np.where(unfired_mask)[0].tolist())
        self._unsunk_hit_set = set(np.where(unsunk_hit_mask)[0].tolist())
        self._unfired_mask = unfired_mask
        self._blocked_mask = blocked_mask

        self._remaining = {}
        for stype, ch in _TYPE_REMAIN_CH.items():
            frac = float(obs[ch, 0, 0])
            cnt = int(round(frac * _TYPE_MAX_COUNT[stype]))
            if cnt > 0:
                self._remaining[stype] = cnt

        # Additional blocking: if a scanned cell has zero density for ALL
        # remaining ship types, it can't contain any ship. Block it.
        if obs.shape[0] >= 15 and self._remaining:
            all_types_zero = np.ones(self.N, dtype=bool)
            for stype in self._remaining:
                ch = _TYPE_SONAR_CH[stype]
                type_dens = obs[ch].ravel()
                # This type has non-zero density somewhere: cell is possible for this type
                type_nonzero = type_dens >= 0.001
                all_types_zero &= ~type_nonzero  # only stays True if ALL types have zero
            # Only apply to scanned cells
            all_types_zero &= sonar_scanned
            # Block these cells
            extra_blocked = np.where(all_types_zero)[0]
            if len(extra_blocked) > 0:
                self._blocked_set.update(extra_blocked.tolist())
                self._blocked_mask |= all_types_zero
                # Also remove from unfired tracking (don't waste shots)
                for idx in extra_blocked:
                    self._unfired_set.discard(idx)
                self._unfired_mask &= ~all_types_zero

        # Count misses adjacent to unsunk hits (for emergency sonar trigger)
        miss_mask = obs[CH_MISSES].ravel() > 0.5
        self._miss_near_hits = 0
        W = self.W
        H = self.H
        for h in self._unsunk_hit_set:
            r, c = divmod(h, W)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W:
                    if miss_mask[nr * W + nc]:
                        self._miss_near_hits += 1

        # Store overall sonar density for heatmap boosting
        self._obs_overall_density = sonar_density

        # Extract per-type sonar constraints from observation channels 11-14
        # Each channel has per-cell type_count/diamond_cells density.
        # Reconstruct (diamond_cell_set, type_counts) for each scanned area.
        if obs.shape[0] >= 15:
            sonar_sub = obs[CH_SONAR_SUB].ravel()
            sonar_des = obs[CH_SONAR_DES].ravel()
            sonar_bat = obs[CH_SONAR_BAT].ravel()
            sonar_car = obs[CH_SONAR_CAR].ravel()
            self._sonar_type_densities = {
                "Submarine": sonar_sub,
                "Destroyer": sonar_des,
                "Battleship": sonar_bat,
                "Carrier": sonar_car,
            }
            self._has_sonar_type_info = True
        else:
            self._has_sonar_type_info = False

    # ------------------------------------------------------------------
    # Sonar
    # ------------------------------------------------------------------

    def _pick_sonar(self, obs):
        """Pick sonar centre using Value-of-Information estimation.

        For each candidate centre, simulate the sonar outcome using the
        current analytical heatmap as a proxy for the posterior.

        VoI(centre) = expected improvement in max fire probability after
        observing the sonar result. Concretely:
        - Compute diamond cells and their current heatmap values
        - Estimate two scenarios: "ships found" (density>0) and "no ships" (density=0)
        - "No ships" → block all diamond cells → recompute max(heatmap)
        - "Ships found" → boost diamond cells → recompute max(heatmap)
        - Weight by probability of each scenario
        - VoI = E[max(new_heatmap)] - max(current_heatmap)

        Falls back to heatmap-weighted coverage if VoI is too slow.
        """
        fleet = self._get_fleet()
        if not fleet:
            return None
        hm = self._analytical_heatmap(fleet)
        hm[~self._unfired_mask] = 0.0

        current_max = hm.max()
        if current_max <= 0:
            return None

        scanned = obs[CH_SONAR_SCANNED]
        blocked = self._blocked_mask.copy()
        W = self.W
        H = self.H
        best, best_voi = None, -1.0

        for r in range(0, H, 1):
            for c in range(0, W, 1):
                # Collect diamond cells that are unfired and unscanned
                diamond_unfired = []
                diamond_hm_sum = 0.0
                for dr in range(-3, 4):
                    for dc in range(-3, 4):
                        if abs(dr) + abs(dc) > 3:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < H and 0 <= nc < W:
                            ni = nr * W + nc
                            if ni in self._unfired_set and scanned[nr, nc] < 0.5:
                                diamond_unfired.append(ni)
                                diamond_hm_sum += hm[ni]

                if not diamond_unfired:
                    continue

                n_diamond = len(diamond_unfired)
                # Estimate P(no ships in diamond) from heatmap
                # If avg heatmap value is low, likely no ships
                avg_p = diamond_hm_sum / n_diamond if n_diamond > 0 else 0.0
                p_empty = max(0.01, 1.0 - min(avg_p * 3.0, 0.99))

                # Scenario 1: No ships found (probability p_empty)
                # → Block all diamond cells → max of remaining heatmap
                hm_empty = hm.copy()
                for ni in diamond_unfired:
                    hm_empty[ni] = 0.0
                max_after_empty = hm_empty.max()

                # Scenario 2: Ships found (probability 1-p_empty)
                # → Diamond cells get boosted, rest stay same
                hm_found = hm.copy()
                for ni in diamond_unfired:
                    hm_found[ni] *= 2.5  # boost — sonar confirms ships here
                max_after_found = hm_found.max()

                # VoI = E[max(new)] - max(current)
                expected_max = p_empty * max_after_empty + (1 - p_empty) * max_after_found
                voi = expected_max - current_max

                # Also add diversity bonus: prefer unscanned areas
                diversity = n_diamond / 25.0  # fraction of max diamond size
                score = voi + 0.1 * diversity

                if score > best_voi:
                    best_voi = score
                    best = (r, c)

        if best is not None:
            return self.N + best[0] * W + best[1]
        return None

    def _pick_emergency_sonar(self, obs):
        """Emergency sonar centred on unsunk hit cluster when hunt is stuck.

        Triggers when there are 5+ misses adjacent to unsunk hits, indicating
        the solver is struggling to find the ship shape. Centres the sonar on
        the centroid of the largest unsunk hit cluster.
        """
        if not self._unsunk_hit_set:
            return None

        W = self.W
        H = self.H
        hits = list(self._unsunk_hit_set)

        # Find centroid of unsunk hits
        rows = [h // W for h in hits]
        cols = [h % W for h in hits]
        cr = int(round(sum(rows) / len(rows)))
        cc = int(round(sum(cols) / len(cols)))

        # Clamp to valid sonar centre
        cr = max(0, min(cr, H - 1))
        cc = max(0, min(cc, W - 1))

        # Reset miss counter so we don't keep using sonars every turn
        self._miss_near_hits = 0

        return self.N + cr * W + cc

    # ------------------------------------------------------------------
    # Fleet helper
    # ------------------------------------------------------------------

    def _get_fleet(self) -> list[str]:
        """Return flat list of remaining ship type names."""
        fleet: list[str] = []
        for stype, cnt in self._remaining.items():
            fleet.extend([stype] * cnt)
        return fleet

    # ------------------------------------------------------------------
    # Heatmap
    # ------------------------------------------------------------------

    def _build_heatmap(self):
        """Build flat probability heatmap of shape (N,)."""
        blocked = self._blocked_set
        unsunk_hits = self._unsunk_hit_set
        has_hits = len(unsunk_hits) > 0

        fleet = self._get_fleet()
        if not fleet:
            return np.zeros(self.N, dtype=np.float64)

        if not has_hits:
            return self._analytical_heatmap(fleet)

        # Filter placements for MC sampling (needs tuple/frozenset repr)
        valid: dict[str, list[tuple[tuple[int, ...], frozenset[int]]]] = {}
        for stype in set(fleet):
            v = []
            # Per-type sonar constraint: if ALL cells in a scanned diamond
            # have type_density=0 for this type, the placement is impossible
            type_blocked_set = set()
            if getattr(self, '_has_sonar_type_info', False):
                type_dens = self._sonar_type_densities.get(stype)
                if type_dens is not None:
                    scanned = self._obs_sonar_scanned
                    type_zero = (type_dens < 0.001) & scanned
                    type_blocked_set = set(np.where(type_zero)[0].tolist())

            for flat_t, flat_fs in self._all_placements[stype]:
                if flat_fs.isdisjoint(blocked):
                    # Per-type: reject if ANY cell is in type-zero sonar area
                    # (a type-T ship cell inside a diamond with 0 type-T count
                    # is impossible, so even 1 overlap invalidates placement)
                    if type_blocked_set and not flat_fs.isdisjoint(type_blocked_set):
                        continue
                    v.append((flat_t, flat_fs))
            valid[stype] = v

        return self._mc_heatmap(fleet, valid, unsunk_hits)

    # -- analytical (search mode) ------------------------------------------

    def _analytical_heatmap(self, fleet):
        """Fast heatmap using numpy arrays -- no MC needed in search mode.

        After computing raw placement counts, applies parity-based
        deprioritisation keyed to the smallest remaining ship size.
        This avoids wasting shots on cells that the smallest ship
        cannot reach given its parity constraint.
        """
        hm = np.zeros(self.N, dtype=np.float64)
        blocked = self._blocked_mask

        type_cnt: dict[str, int] = defaultdict(int)
        for s in fleet:
            type_cnt[s] += 1

        for stype, cnt in type_cnt.items():
            pl = self._np_placements[stype]  # (M, size)
            if pl.shape[0] == 0:
                continue
            # Filter: no blocked cells in placement
            ok = ~np.any(blocked[pl], axis=1)  # (M,) bool
            # Per-type sonar filter: if ALL cells of a placement are in a
            # scanned area where this type has 0 density, the placement is
            # impossible (no ships of this type there).
            if getattr(self, '_has_sonar_type_info', False):
                type_dens = self._sonar_type_densities.get(stype)
                if type_dens is not None:
                    scanned = self._blocked_mask | (type_dens > -1)  # all cells
                    sonar_scanned_flat = (
                        np.asarray(getattr(self, '_sonar_scanned_flat',
                                           np.zeros(self.N, dtype=np.float32))) > 0.5
                        if hasattr(self, '_sonar_scanned_flat') else
                        np.zeros(self.N, dtype=bool)
                    )
                    # Simpler: check if the type density is 0 for all cells in placement
                    # AND all those cells are sonar-scanned
                    type_zero = (type_dens < 0.001)
                    obs_scanned = getattr(self, '_obs_sonar_scanned', np.zeros(self.N, dtype=bool))
                    type_blocked = type_zero & obs_scanned
                    # A placement is blocked for this type if ANY cell is in type_blocked
                    # (a type-T cell inside a diamond with 0 type-T is impossible)
                    any_type_blocked = np.any(type_blocked[pl], axis=1)  # (M,)
                    ok &= ~any_type_blocked
            good = pl[ok]  # (M', size)
            # Accumulate with sonar density weighting
            if getattr(self, '_has_sonar_type_info', False) and good.shape[0] > 0:
                type_dens = self._sonar_type_densities.get(stype)
                if type_dens is not None:
                    # Weight each placement by (1 + sum of type density for its cells)
                    # This boosts placements in regions where sonar detected this type
                    placement_dens = type_dens[good]  # (M', size)
                    weights = 1.0 + placement_dens.sum(axis=1)  # (M',)
                    weights *= cnt
                    # Broadcast weight to each cell of each placement
                    cell_weights = np.repeat(weights, good.shape[1])  # (M' * size,)
                    np.add.at(hm, good.ravel(), cell_weights)
                else:
                    np.add.at(hm, good.ravel(), cnt)
            else:
                np.add.at(hm, good.ravel(), cnt)

        mx = hm.max()
        if mx > 0:
            hm /= mx

        # Parity filtering: deprioritise cells that don't match the
        # parity of the smallest remaining ship.  Only applied in search
        # mode (no unsunk hits) so we don't interfere with hunt logic.
        # Post-sink parity update: once subs are sunk, min_size increases
        # and the effective parity stride changes automatically.
        if len(self._unsunk_hit_set) == 0:
            min_size = min(SHIP_TYPES[stype]["size"] for stype in type_cnt)
            # For ships of size >= 3, a stride-2 checkerboard is optimal
            # since any ship of size 3+ must cover a stride-2 cell.
            # For size 2, stride 2 is the natural checkerboard.
            # For size >= 4, stride 3 may be too aggressive; clamp to 2.
            parity_stride = min(min_size, 2)
            parity = np.empty(self.N, dtype=np.float64)
            for idx in range(self.N):
                r, c = divmod(idx, self.W)
                if (r + c) % parity_stride == 0:
                    parity[idx] = 1.0
                else:
                    parity[idx] = 1.0  # disabled: density weighting is better
            hm *= parity

        # Boost cells in scanned regions where overall sonar density is high.
        # Cells with sonar_density > 0 are more likely to contain ships.
        # Unscanned cells keep their base heatmap value (no penalty).
        if hasattr(self, '_obs_sonar_scanned') and hasattr(self, '_obs_overall_density'):
            scanned = self._obs_sonar_scanned
            dens = self._obs_overall_density
            boost = np.where(scanned, 1.0 + 2.0 * dens, 1.0)
            hm *= boost

        return hm

    # -- hit clustering (hunt mode bonus) ------------------------------------

    def _hit_direction_bonus(self):
        """Compute directional bonus array from unsunk hit clusters.

        Groups unsunk hits into connected components (4-connected), then
        for each cluster:
        - Single hit: boost all 4 neighbours equally.
        - Collinear (same row): boost extending left/right ends heavily.
        - Collinear (same col): boost extending top/bottom ends heavily.
        - Otherwise: boost all unfired neighbours of the cluster.
        """
        bonus = np.zeros(self.N, dtype=np.float64)
        hits = list(self._unsunk_hit_set)
        if not hits:
            return bonus

        W = self.W
        H = self.H
        unfired = self._unfired_set

        # Build connected components via union-find on 4-adjacency
        parent: dict[int, int] = {h: h for h in hits}
        hit_set = set(hits)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for h in hits:
            r, c = divmod(h, W)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                ni = nr * W + nc
                if ni in hit_set:
                    union(h, ni)

        # Group by component
        clusters: dict[int, list[int]] = defaultdict(list)
        for h in hits:
            clusters[find(h)].append(h)

        for _root, cluster in clusters.items():
            if len(cluster) == 1:
                # Single hit: boost all 4 unfired neighbours
                h = cluster[0]
                r, c = divmod(h, W)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < H and 0 <= nc < W:
                        ni = nr * W + nc
                        if ni in unfired:
                            bonus[ni] += 5.0
            else:
                rows = [divmod(h, W)[0] for h in cluster]
                cols = [divmod(h, W)[1] for h in cluster]
                same_row = len(set(rows)) == 1
                same_col = len(set(cols)) == 1

                if same_row:
                    # Extend left/right of the line
                    r = rows[0]
                    min_c, max_c = min(cols), max(cols)
                    # Extend left
                    nc = min_c - 1
                    if 0 <= nc < W:
                        ni = r * W + nc
                        if ni in unfired:
                            bonus[ni] += 15.0
                    # Extend right
                    nc = max_c + 1
                    if 0 <= nc < W:
                        ni = r * W + nc
                        if ni in unfired:
                            bonus[ni] += 15.0
                    # Also boost any gaps in the line
                    for gc in range(min_c + 1, max_c):
                        ni = r * W + gc
                        if ni in unfired:
                            bonus[ni] += 10.0
                elif same_col:
                    # Extend top/bottom of the line
                    c = cols[0]
                    min_r, max_r = min(rows), max(rows)
                    nr = min_r - 1
                    if 0 <= nr < H:
                        ni = nr * W + c
                        if ni in unfired:
                            bonus[ni] += 15.0
                    nr = max_r + 1
                    if 0 <= nr < H:
                        ni = nr * W + c
                        if ni in unfired:
                            bonus[ni] += 15.0
                    for gr in range(min_r + 1, max_r):
                        ni = gr * W + c
                        if ni in unfired:
                            bonus[ni] += 10.0
                else:
                    # Non-linear cluster (e.g. T-ship partial hits):
                    # boost all unfired neighbours of every cell
                    for h in cluster:
                        r, c = divmod(h, W)
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < H and 0 <= nc < W:
                                ni = nr * W + nc
                                if ni in unfired:
                                    bonus[ni] += 5.0

        return bonus

    # -- shape-completion bonus (hunt mode) --------------------------------

    def _shape_completion_bonus(self):
        """Compute bonus from shape-matching: for each unsunk hit cluster,
        enumerate ship placements that cover ALL hits in the cluster and
        boost the uncovered cells proportionally.

        This helps the solver recognise partial T-shapes (Battleship) and
        Z-shapes (Carrier) and target the completing cells.
        """
        bonus = np.zeros(self.N, dtype=np.float64)
        hits = list(self._unsunk_hit_set)
        if not hits:
            return bonus

        W = self.W
        H = self.H
        blocked = self._blocked_set
        unfired = self._unfired_set

        # Build connected components (same union-find as _hit_direction_bonus)
        parent: dict[int, int] = {h: h for h in hits}
        hit_set = set(hits)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for h in hits:
            r, c = divmod(h, W)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                ni = nr * W + nc
                if ni in hit_set:
                    union(h, ni)

        clusters: dict[int, list[int]] = defaultdict(list)
        for h in hits:
            clusters[find(h)].append(h)

        # Precompute type-zero blocked sets for per-type sonar filtering
        type_blocked_sets = {}
        if getattr(self, '_has_sonar_type_info', False):
            for stype in self._remaining:
                type_dens = self._sonar_type_densities.get(stype)
                if type_dens is not None:
                    scanned = self._obs_sonar_scanned
                    type_zero = (type_dens < 0.001) & scanned
                    type_blocked_sets[stype] = set(np.where(type_zero)[0].tolist())

        for _root, cluster in clusters.items():
            cluster_fs = frozenset(cluster)
            # For each remaining ship type, check placements covering ALL cluster hits
            for stype in self._remaining:
                type_blocked = type_blocked_sets.get(stype, set())
                for flat_t, flat_fs in self._all_placements[stype]:
                    # Placement must cover ALL hits in cluster
                    if not cluster_fs.issubset(flat_fs):
                        continue
                    # Placement must not overlap blocked cells
                    if not flat_fs.isdisjoint(blocked):
                        continue
                    # Per-type sonar filter: reject if ANY cell is in type-zero area
                    if type_blocked and not flat_fs.isdisjoint(type_blocked):
                        continue
                    # Boost uncovered unfired cells in this placement
                    for idx in flat_t:
                        if idx in unfired and idx not in cluster_fs:
                            bonus[idx] += 25.0

        return bonus

    # -- Monte Carlo (hunt mode) -------------------------------------------

    def _mc_heatmap(self, fleet, valid, unsunk_hits):
        """MC sampling to build heatmap when unsunk hits constrain placements."""
        hm = np.zeros(self.N, dtype=np.float64)
        hit_fs = frozenset(unsunk_hits)

        # Separate hit-covering placements
        covering: dict[str, list[tuple[tuple[int, ...], frozenset[int]]]] = {}
        for stype in set(fleet):
            c = []
            for flat_t, flat_fs in valid[stype]:
                if not flat_fs.isdisjoint(hit_fs):
                    c.append((flat_t, flat_fs))
            covering[stype] = c

        rng = np.random.default_rng()
        n_valid = 0
        # Dynamic sample target based on hunt difficulty
        n_unsunk = len(unsunk_hits)
        if n_unsunk >= 3:
            target = 3000  # easier to constrain with more hits
        elif n_unsunk >= 1:
            target = 5000  # 1-2 unsunk hits: need more samples for accuracy
        else:
            target = self.n_samples
        max_attempts = target * 6
        # Time budget: 4 seconds for hunt mode (accuracy > speed)
        t_start = time.monotonic()
        t_budget = 4.0

        consec_fail = 0
        for attempt in range(max_attempts):
            if n_valid >= target:
                break
            if attempt & 0xFF == 0 and attempt > 0:
                if time.monotonic() - t_start > t_budget:
                    break

            # After 3 consecutive failures, try relaxed mode (cover MOST hits)
            relaxed = consec_fail >= 3
            sample = self._try_sample(fleet, valid, covering, hit_fs, rng,
                                      relaxed=relaxed)
            if sample is not None:
                n_valid += 1
                consec_fail = 0
                for flat_t in sample:
                    for idx in flat_t:
                        hm[idx] += 1.0
            else:
                consec_fail += 1

        if n_valid > 0:
            hm /= n_valid
        else:
            # Fallback: analytical heatmap (hit bonus added below)
            hm = self._analytical_heatmap(fleet)

        # Shape-completion bonus (T-shape, Z-shape awareness)
        hm += self._shape_completion_bonus()
        return hm

    def _try_sample(self, fleet, valid, covering, hit_fs, rng,
                    relaxed=False):
        """Try to sample one valid fleet placement consistent with hit constraints.

        When relaxed=True, accept placements that leave some hits uncovered
        (covers MOST hits instead of ALL).

        Returns list of flat_tuple (one per ship) or None on failure.
        """
        n_ships = len(fleet)
        order = rng.permutation(n_ships).tolist()

        occupied: set[int] = set()
        placed: list[tuple[int, ...] | None] = [None] * n_ships
        uncovered = set(hit_fs)

        # Sort: ships that can cover hits go first
        hit_first = []
        free_later = []
        for i in order:
            stype = fleet[i]
            if uncovered and covering[stype]:
                hit_first.append(i)
            else:
                free_later.append(i)
        sequence = hit_first + free_later

        for i in sequence:
            stype = fleet[i]

            if uncovered and covering[stype]:
                # Build candidates covering uncovered hits, not overlapping occupied
                cands = []
                for flat_t, flat_fs in covering[stype]:
                    if flat_fs.isdisjoint(occupied):
                        n_cov = len(flat_fs & uncovered)
                        if n_cov > 0:
                            cands.append((flat_t, flat_fs, n_cov))

                if not cands:
                    # Exhaustive retry: try ALL covering placements (any hit
                    # overlap, not just uncovered) before falling back
                    for flat_t2, flat_fs2 in covering[stype]:
                        if flat_fs2.isdisjoint(occupied):
                            flat_t, flat_fs = flat_t2, flat_fs2
                            cands = [(flat_t, flat_fs, 0)]  # mark found
                            break
                if not cands:
                    # Last resort: any valid non-overlapping placement
                    src = valid[stype]
                    n = len(src)
                    if n == 0:
                        return None
                    start = int(rng.integers(0, n))
                    found = False
                    for offset in range(n):
                        j = (start + offset) % n
                        flat_t, flat_fs = src[j]
                        if flat_fs.isdisjoint(occupied):
                            found = True
                            break
                    if not found:
                        return None
                else:
                    # Weighted random selection by coverage count
                    total_w = 0.0
                    for c in cands:
                        total_w += c[2] + 0.1
                    r_val = rng.random() * total_w
                    acc = 0.0
                    flat_t, flat_fs = cands[-1][0], cands[-1][1]
                    for c in cands:
                        acc += c[2] + 0.1
                        if acc >= r_val:
                            flat_t, flat_fs = c[0], c[1]
                            break
            else:
                # Free ship: random non-overlapping placement
                src = valid[stype]
                n = len(src)
                if n == 0:
                    return None
                start = int(rng.integers(0, n))
                found = False
                for offset in range(n):
                    j = (start + offset) % n
                    flat_t, flat_fs = src[j]
                    if flat_fs.isdisjoint(occupied):
                        found = True
                        break
                if not found:
                    return None

            occupied.update(flat_t)
            placed[i] = flat_t
            uncovered -= flat_fs

        if uncovered:
            # In relaxed mode, accept if we covered at least half the hits
            if relaxed and len(uncovered) < len(hit_fs) / 2:
                return placed
            return None
        return placed


# ======================================================================
# Test harness
# ======================================================================

def run_benchmark(n_games=200, solver_class=MCSolver, n_samples=2000, seed=42):
    """Run n_games games and report statistics."""
    from battleship_env.env import BattleshipEnv

    env = BattleshipEnv(enemy_move_prob=0.02, enemy_move_max=3)
    solver = solver_class(
        board_height=env.board_height,
        board_width=env.board_width,
        n_samples=n_samples,
    )

    shots_list = []
    t0 = time.time()

    for game_idx in range(n_games):
        obs, info = env.reset(seed=seed + game_idx)
        solver.reset()

        terminated = False
        truncated = False
        total_actions = 0
        max_actions = 400

        while not (terminated or truncated) and total_actions < max_actions:
            action = solver.act(obs)
            obs_next, reward, terminated, truncated, info = env.step(action)
            solver.update(action, obs_next, reward, info)
            obs = obs_next
            total_actions += 1

        shots = info.get("total_shots", total_actions)
        shots_list.append(shots)

        elapsed = time.time() - t0
        avg_so_far = np.mean(shots_list)
        if (game_idx + 1) % 10 == 0 or game_idx == 0:
            print(
                f"Game {game_idx + 1:4d}/{n_games}: "
                f"shots={shots:3d}  "
                f"avg={avg_so_far:.1f}  "
                f"elapsed={elapsed:.1f}s"
            )

    elapsed = time.time() - t0
    shots_arr = np.array(shots_list)

    print("\n" + "=" * 60)
    print(f"Solver: {solver_class.__name__} (n_samples={n_samples})")
    print(f"Games:  {n_games}")
    print(f"Mean:   {shots_arr.mean():.1f}")
    print(f"Median: {np.median(shots_arr):.1f}")
    print(f"Min:    {shots_arr.min()}")
    print(f"Max:    {shots_arr.max()}")
    print(f"Std:    {shots_arr.std():.1f}")
    print(f"Time:   {elapsed:.1f}s ({elapsed / n_games:.2f}s/game)")
    print("=" * 60)

    return shots_arr


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MC Battleship Solver Benchmark")
    parser.add_argument("--games", type=int, default=200, help="Number of games")
    parser.add_argument("--samples", type=int, default=2000, help="MC samples per move")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    args = parser.parse_args()

    run_benchmark(
        n_games=args.games,
        solver_class=MCSolver,
        n_samples=args.samples,
        seed=args.seed,
    )
