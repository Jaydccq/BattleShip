REWARD_PRESETS = {
    "default": {
        "reward_hit": 1.0,
        "reward_sink": 5.0,
        "reward_win": 10.0,
        "reward_miss": -0.1,
        "reward_repeat": -1.0,
        "reward_step": -0.01,
    },
    "dense": {
        "reward_hit": 2.0,
        "reward_sink": 10.0,
        "reward_win": 50.0,
        "reward_miss": -0.2,
        "reward_repeat": -2.0,
        "reward_step": -0.02,
    },
    "sparse": {
        "reward_hit": 0.0,
        "reward_sink": 0.0,
        "reward_win": 1.0,
        "reward_miss": 0.0,
        "reward_repeat": -1.0,
        "reward_step": 0.0,
    },
    "curriculum": {
        "reward_hit": 0.5,
        "reward_sink": 2.0,
        "reward_win": 20.0,
        "reward_miss": -0.05,
        "reward_repeat": -1.0,
        "reward_step": -0.005,
    },
}
