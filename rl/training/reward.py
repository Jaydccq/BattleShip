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
    # Variant: slightly weaker information-gain shaping to test whether the
    # Phase 5b bonus is still a bit too eager under the newer local CUDA setup.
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
    # Variant: stronger information-gain shaping for a more aggressive scan
    # policy while keeping the rest of the 109.6-winning Phase 5b preset fixed.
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
        "reward_sonar_info_gain": 0.3,
    },
    # Variant: slightly cheaper sonar to test whether the best local policy is
    # still over-penalizing information gathering.
    "efficiency_v2_infogain_sonar020": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.45,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
        "reward_sonar": -0.2,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15,
        "reward_sonar_info_gain": 0.2,
    },
    # Variant: slightly more expensive sonar to pressure scan timing while
    # leaving the info-gain reward untouched.
    "efficiency_v2_infogain_sonar030": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.45,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
        "reward_sonar": -0.3,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15,
        "reward_sonar_info_gain": 0.2,
    },
    # Variant: slightly softer miss penalty to test whether the current preset
    # is discouraging exploration too early.
    "efficiency_v2_infogain_miss040": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.4,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
        "reward_sonar": -0.25,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15,
        "reward_sonar_info_gain": 0.2,
    },
    # Variant: slightly harsher miss penalty to test whether stronger pressure
    # toward high-probability shots helps after fine-tuning.
    "efficiency_v2_infogain_miss050": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.5,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
        "reward_sonar": -0.25,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15,
        "reward_sonar_info_gain": 0.2,
    },
    # Variant: slightly stronger per-step pressure while keeping the
    # best-performing Phase 5b info-gain structure unchanged otherwise.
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
    # Combination of the two strongest local screening signals so far:
    # slightly weaker info-gain shaping plus a slightly softer per-step cost.
    "efficiency_v2_infogain_015_step0015": {
        "reward_hit": 1.0,
        "reward_sink": 3.0,
        "reward_win": 10.0,
        "reward_miss": -0.45,
        "reward_repeat": -2.0,
        "reward_step": -0.015,
        "reward_sonar": -0.25,
        "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15,
        "reward_sonar_info_gain": 0.15,
    },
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
    # autoresearch: softer miss (-0.35)
    "ar_miss035": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 10.0,
        "reward_miss": -0.35, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.2,
    },
    # autoresearch: cheaper sonar (-0.15)
    "ar_sonar015": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 10.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.15, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.2,
    },
    # autoresearch: lighter step (-0.01)
    "ar_step001": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 10.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.01,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.2,
    },
    # autoresearch: lower info-gain (0.1)
    "ar_infogain01": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 10.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.1,
    },
    # autoresearch: win=15
    "ar_win15": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 15.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.2,
    },
    # autoresearch: sink=5
    "ar_sink5": {
        "reward_hit": 1.0, "reward_sink": 5.0, "reward_win": 10.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.2,
    },
    # autoresearch: no step penalty
    "ar_nostep": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 10.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": 0.0,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.2,
    },
    # autoresearch: hit=1.5
    "ar_hit15": {
        "reward_hit": 1.5, "reward_sink": 3.0, "reward_win": 10.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.2,
    },
    # autoresearch: lighter repeat penalty (-1.0 vs -2.0)
    "ar_repeat1": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 10.0,
        "reward_miss": -0.45, "reward_repeat": -1.0, "reward_step": -0.02,
        "reward_sonar": -0.25, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.2,
    },
    # autoresearch: sonar=-0.20 + info_gain=0.3 (stronger IG)
    "ar_sonar020_ig03": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 10.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.20, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.3,
    },
    # autoresearch: sonar=-0.15 + win=15 combo
    "ar_sonar015_win15": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 15.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.15, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.2,
    },
    # autoresearch: sonar=-0.15 + info_gain=0.1 combo
    "ar_sonar015_ig01": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 10.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.15, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.1,
    },
    # autoresearch: sonar=-0.15 + win=15 + info_gain=0.1 triple combo
    "ar_triple": {
        "reward_hit": 1.0, "reward_sink": 3.0, "reward_win": 15.0,
        "reward_miss": -0.45, "reward_repeat": -2.0, "reward_step": -0.02,
        "reward_sonar": -0.15, "reward_adjacency": 0.0,
        "reward_sonar_ship": 0.15, "reward_sonar_info_gain": 0.1,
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
