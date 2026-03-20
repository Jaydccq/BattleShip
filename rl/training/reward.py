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
    # Mar 20 loop candidate: slightly weaker info-gain shaping to see whether
    # the 0.25 variant overshot while 0.2 remained slightly underpowered.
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
    # Mar 20 loop candidate: stronger info-gain bonus while keeping the rest
    # of the best 109.6 preset unchanged.
    "efficiency_v2_infogain_030": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.45,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
        "reward_sonar": -0.25,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15,
        "reward_sonar_info_gain": 0.30,
    },
    # Mar 20 loop candidate: slightly cheaper sonar to preserve all 3 scans
    # while making exploration less costly in the early game.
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
        "reward_sonar_info_gain": 0.20,
    },
    # Mar 20 loop candidate: slightly more expensive sonar to test whether the
    # current policy is over-scanning low-value regions despite using all 3.
    "efficiency_v2_infogain_sonar030": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.45,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
        "reward_sonar": -0.30,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15,
        "reward_sonar_info_gain": 0.20,
    },
    # Mar 20 loop candidate: slightly softer miss penalty to avoid overfitting
    # to conservative local probes after sonar narrows the board.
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
        "reward_sonar_info_gain": 0.20,
    },
    # Mar 20 loop candidate: slightly harsher miss penalty to push sharper shot
    # selection after the current best model's search narrows the target region.
    "efficiency_v2_infogain_miss050": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.50,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
        "reward_sonar": -0.25,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15,
        "reward_sonar_info_gain": 0.20,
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
    # Mar 20 loop candidate: slightly weaker per-step pressure than the 109.6
    # preset to reduce premature local commitment after the three sonar scans.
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
}
