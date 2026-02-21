REWARD_PRESETS = {
    "default": {
        "reward_hit": 1.0,
        "reward_sunk": 10.0,
        "reward_win": 100.0,
        "reward_miss": -0.1,
        "reward_repeat": -1.0,
        "reward_step": -0.01,
    },
    "dense": {
        "reward_hit": 5.0,
        "reward_sink": 50.0,
        "reward_win": 500.0,
        "reward_miss": -0.5,
        "reward_repeat": -10.0,
        "reward_step": -0.05,
    },
    "sparse": {
        "reward_hit": 0.0,
        "reward_sink": 0.0,
        "reward_win": 1.0,
        "reward_miss": 0.0,
        "reward_repeat": -1.0,
        "reward_step": 0.0,
    },
}
