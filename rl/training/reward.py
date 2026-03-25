REWARD_PRESETS = {
    "default": {
        "reward_hit": 1.0,
        "reward_sink": 5.0,
        "reward_win": 10.0,
        "reward_miss": -0.1,
        "reward_repeat": -1.0,
        "reward_step": -0.01,
        "reward_sonar": 0.0,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.0,
    },
    "dense": {
        "reward_hit": 2.0,
        "reward_sink": 10.0,
        "reward_win": 50.0,
        "reward_miss": -0.2,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
        "reward_sonar": 0.0,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.0,
    },
    "sparse": {
        "reward_hit": 0.0,
        "reward_sink": 0.0,
        "reward_win": 1.0,
        "reward_miss": 0.0,
        "reward_repeat": -1.0,
        "reward_step": 0.0,
        "reward_sonar": 0.0,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.0,
    },
    "curriculum": {
        "reward_hit": 0.5,
        "reward_sink": 2.0,
        "reward_win": 20.0,
        "reward_miss": -0.05,
        "reward_repeat": -1.0,
        "reward_step": -0.005,
        "reward_sonar": 0.0,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.0,
    },
    "v2": {
        "reward_hit": 1.0,
        "reward_sink": 5.0,
        "reward_win": 50.0,
        "reward_miss": -0.1,
        "reward_repeat": -1.0,
        "reward_step": 0.0,
        "reward_sonar": -0.05,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.0,
    },
    "converge": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.3,
        "reward_repeat": -2.0,
        "reward_step": 0.0,
        "reward_sonar": 0.0,
        "reward_adjacency": 0.5,
        "reward_sonar_ship": 0.0,
    },
    "sonar": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.3,
        "reward_repeat": -2.0,
        "reward_step": 0.0,
        "reward_sonar": -0.2,
        "reward_adjacency": 0.5,
        "reward_sonar_ship": 0.15,
    },
    # Phase 4: efficiency-focused fine-tuning
    # Adds per-step penalty (-0.02) and stronger miss penalty (-0.45)
    # to directly optimize for fewer shots, not just winning.
    "efficiency": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.45,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
        "reward_sonar": -0.2,
        "reward_adjacency": 0.5,
        "reward_sonar_ship": 0.15,
    },
    # Phase 5a: remove adjacency conflict, keep sonar cost + ship bonus unchanged.
    # Hypothesis: reward_adjacency=0.5 competes with sonar's global search goal,
    # causing the model to over-probe locally instead of scanning new regions.
    # reward_sonar slightly more negative to discourage wasteful scans.
    "efficiency_v2": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.45,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
        "reward_sonar": -0.25,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15,
        "reward_sonar_info_gain": 0.0,
    },
    # Phase 5b: information-gain sonar reward (conservative probe).
    # Adds new_unknown_cells * density bonus on top of the flat ship bonus
    # rather than replacing it. reward_sonar_info_gain=0.2 keeps the bonus
    # magnitude comparable to the old 0.15 * total_ship_squares signal.
    # Only run if Phase 5a best_model beats Phase 4 across multiple seeds.
    "efficiency_v2_infogain": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.45,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
        "reward_sonar": -0.25,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15,
        "reward_sonar_info_gain": 0.2,
    },
    # Variant: keep information-gain sonar shaping but remove the flat
    # ship-count bonus, so scans are rewarded only for uncovering new
    # high-density areas rather than re-confirming already likely regions.
    "efficiency_v2_infogain_pure": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.45,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
        "reward_sonar": -0.25,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.0,
        "reward_sonar_info_gain": 0.2,
    },
    # Variant: slightly stronger information-gain shaping while keeping the
    # flat ship-count bonus that proved useful in the original Phase 5b preset.
    "efficiency_v2_infogain_025": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.45,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
        "reward_sonar": -0.25,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15,
        "reward_sonar_info_gain": 0.25,
    },
    # Candidate: weaker info-gain bonus in case 0.2 slightly over-commits the
    # policy to early sonar-driven local search.
    "efficiency_v2_infogain_015": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.45,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
        "reward_sonar": -0.25,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15,
        "reward_sonar_info_gain": 0.15,
    },
    # Candidate: slightly softer miss penalty to avoid becoming too conservative
    # after sonar narrows the search region.
    "efficiency_v2_infogain_miss040": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.40,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
        "reward_sonar": -0.25,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15,
        "reward_sonar_info_gain": 0.2,
    },
    # Variant: slightly stronger per-step pressure while keeping the
    # best-performing Phase 5b info-gain structure unchanged otherwise.
    "efficiency_v2_infogain_step0025": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.45,
        "reward_repeat": -2.0,
        "reward_step": -0.025,
        "reward_sonar": -0.25,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15,
        "reward_sonar_info_gain": 0.2,
    },
    # Candidate: slightly weaker per-step pressure to reduce premature local
    # commitment once all sonar scans have been used.
    "efficiency_v2_infogain_step0015": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.45,
        "reward_repeat": -2.0,
        "reward_step": -0.015,
        "reward_sonar": -0.25,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15,
        "reward_sonar_info_gain": 0.2,
    },
    # Candidate: slightly cheaper sonar to preserve aggressive exploration
    # without removing the information-gain shaping.
    "efficiency_v2_infogain_sonar020": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.45,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
        "reward_sonar": -0.20,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15,
        "reward_sonar_info_gain": 0.2,
    },
    # Autoresearch candidates — mar21
    # Higher info-gain signal: reward more aggressively for scanning unknown dense areas
    "ar_infogain_035": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 10.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.35,
    },
    # Stronger miss penalty: push model harder to not waste shots
    "ar_miss050": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 10.0,
        "reward_miss": -0.50, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.2,
    },
    # More expensive sonar: discourage low-information scans more strongly
    "ar_sonar030": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 10.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.30, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.2,
    },
    # Combo: stronger miss + stronger info_gain — push for precision everywhere
    "ar_miss050_infogain030": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 10.0,
        "reward_miss": -0.50, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.30,
    },
    # Bigger win bonus: stronger terminal signal
    "ar_win15": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 15.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.2,
    },
    # Stage 1 after BC: recover sonar/target behavior without rewarding
    # extra local misses around existing hits.
    "bc_restore": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.45,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
        "reward_sonar": -0.2,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15,
    },

    # ── v14 candidates ──────────────────────────────────────────────────────────
    # Strategy: escape the 114-shot local optimum via 3 orthogonal axes:
    # (A) Amplified hit signal — stronger gradient toward finding ships
    # (B) Sonar-first — positive sonar base reward teaches scan-before-fire
    # (C) High entropy (set in training args, not here) — forced exploration

    # A. Amplified hit/sink/win signal (same miss structure as v10_hit_strong)
    # 4× hit, sink, win → clearer gradient toward finishing games fast
    "v14_precision": {
        "reward_hit": 4.0, "reward_sink": 10.0, "reward_win": 25.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.2, "reward_sonar_info_gain": 0.25,
    },

    # B. Sonar-first: positive sonar base + very high info-gain bonus
    # Teaches scan-before-fire: model learns to use sonar to locate ships
    # before committing a shot. Softer miss penalty so it's not afraid to fire.
    "v14_sonar_first": {
        "reward_hit": 3.0, "reward_sink": 8.0, "reward_win": 20.0,
        "reward_miss": -0.30, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": 0.05, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.3, "reward_sonar_info_gain": 0.5,
    },

    # C. Win-scaled: massive win bonus relative to per-step cost
    # Terminal reward 40× step cost → very strong signal to end the game quickly
    "v14_win_dominant": {
        "reward_hit": 3.0, "reward_sink": 8.0, "reward_win": 40.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.2, "reward_sonar_info_gain": 0.3,
    },
    # ────────────────────────────────────────────────────────────────────────────

    # v10 candidates — targeting sub-100 shots (fine-tuned from v9_01 117-shot checkpoint)
    #
    # Diagnosis: v9 showed LR/epoch/clip sweeps all plateau at 117-120 in 45min.
    # The bottleneck is training duration + reward signal strength, not hyperparams.
    # These presets explore fundamentally different reward shapes.

    # 1. Much stronger step penalty: every wasted shot costs 2.5x more.
    #    Forces the agent to prioritize efficiency as the PRIMARY objective.
    "v10_step005": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 10.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.05,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.2,
    },

    # 2. Stronger hit/sink ratio: make finding and sinking ships 3x more rewarding.
    #    Hypothesis: current hit=1.0 is too weak vs miss=-0.45 → agent plays safe
    #    instead of aggressively seeking ships.
    "v10_hit_strong": {
        "reward_hit": 3.0, "reward_sink": 8.0, "reward_win": 15.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.2,
    },

    # 3. Hunt mode: restore strong adjacency bonus after removing it in efficiency_v2.
    #    Hypothesis: without adjacency, the agent doesn't aggressively exploit hits.
    #    Accept the sonar/adjacency conflict tradeoff to improve hunt behavior.
    "v10_hunt": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 10.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.25, "reward_adjacency": 1.5,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.2,
    },

    # 4. Aggressive miss penalty: nearly 2x stricter. Combined with step pressure,
    #    forces the agent to only fire where it's confident ships exist.
    "v10_aggressive": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 10.0,
        "reward_miss": -0.80, "reward_repeat": -3.0, "reward_step": -0.03,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.2,
    },

    # 5. Balanced boost: moderate increase across all signals simultaneously.
    #    Step=-0.04, miss=-0.60, hit=2.0, sink=5.0 — avoids extremes.
    "v10_balanced": {
        "reward_hit": 2.0, "reward_sink": 5.0, "reward_win": 12.0,
        "reward_miss": -0.60, "reward_repeat": -2.0, "reward_step": -0.04,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.2,
    },
}
