from __future__ import annotations

import numpy as np


class RandomAgent:

    def __init__(self, board_height=20, board_width=10):
        self.board_height = board_height
        self.board_width = board_width
        self.board_cells = board_height * board_width
        self.sonar_remaining = 3

    def reset(self):
        self.sonar_remaining = 3

    def act(self, obs, rng):
        unfired = obs[2].flatten()
        valid_fire = np.where(unfired > 0.5)[0]

        candidates = list(valid_fire)
        if self.sonar_remaining > 0:
            sonar_actions = [self.board_cells + i for i in range(self.board_cells)]
            candidates.extend(sonar_actions)

        if len(candidates) == 0:
            return 0

        action = int(rng.choice(candidates))

        # Track sonar usage
        if action >= self.board_cells:
            self.sonar_remaining -= 1

        return action
