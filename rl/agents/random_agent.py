from __future__ import annotations

import numpy as np


class RandomAgent:

    def __init__(self, board_height=20, board_width=10):
        self.board_height = board_height
        self.board_width = board_width

    def reset(self):
        pass

    def act(self, obs, rng):
        unfired = obs[2].flatten()
        valid = np.where(unfired > 0.5)[0]
        if len(valid) == 0:
            return 0
        return int(rng.choice(valid))
