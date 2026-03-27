"""Episode-based prioritized replay buffer for DRQN training.

Stores complete episodes and samples fixed-length subsequences with burn-in
prefixes. Uses proportional prioritized replay (Schaul et al., 2015) with
priority based on the maximum TD error observed within each episode.

Key design decisions:
- Episodes stored in full; random start positions sampled for subsequences
- Burn-in prefix processed with no gradient to warm up GRU hidden state
- N-step returns computed on-the-fly during sampling
- Padding with zeros + masking for episodes shorter than the requested window
"""

from __future__ import annotations

import numpy as np


class EpisodeReplayBuffer:
    """Prioritized episode replay buffer for DRQN.

    Stores complete episodes and yields subsequences of
    (burn_in_length + sequence_length) timesteps, suitable for recurrent
    Q-learning with GRU burn-in.
    """

    def __init__(
        self,
        max_episodes: int = 5000,
        sequence_length: int = 40,
        burn_in_length: int = 10,
        alpha: float = 0.9,
        beta_start: float = 0.4,
        beta_end: float = 1.0,
        beta_anneal_steps: int = 500_000,
        eps: float = 1e-6,
    ):
        self.max_episodes = max_episodes
        self.sequence_length = sequence_length
        self.burn_in_length = burn_in_length
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_anneal_steps = beta_anneal_steps
        self.eps = eps

        # Circular buffer of episodes
        self._episodes: list[dict | None] = [None] * max_episodes
        self._priorities: np.ndarray = np.zeros(max_episodes, dtype=np.float64)
        self._size = 0  # number of valid episodes currently stored
        self._pos = 0   # next write position (circular)
        self._total_steps = 0  # current number of steps counted

        # For beta annealing
        self._sample_count = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def size(self) -> int:
        """Number of episodes currently stored."""
        return self._size

    @property
    def total_steps(self) -> int:
        """Total number of timesteps across all stored episodes."""
        return self._total_steps

    def add_episode(self, episode: dict, priority: float = 1.0) -> None:
        """Store a complete episode.

        Args:
            episode: dict with keys:
                'obs':     np.ndarray (T, 11, 20, 10) float32
                'actions': np.ndarray (T,)            int
                'rewards': np.ndarray (T,)            float
                'masks':   np.ndarray (T, 400)        bool — action masks
                'dones':   np.ndarray (T,)            bool
                'source':  str — 'expert' or 'self'
            priority: initial priority (positive float)
        """
        ep_len = len(episode["obs"])
        assert ep_len > 0, "Cannot add empty episode"

        # If overwriting an old episode, subtract its length from total_steps
        if self._episodes[self._pos] is not None:
            self._total_steps -= len(self._episodes[self._pos]["obs"])

        self._episodes[self._pos] = episode
        self._priorities[self._pos] = max(priority, self.eps) ** self.alpha
        self._total_steps += ep_len

        self._pos = (self._pos + 1) % self.max_episodes
        self._size = min(self._size + 1, self.max_episodes)

    def sample(
        self,
        batch_size: int = 32,
        n_step: int = 5,
        gamma: float = 0.997,
    ) -> dict:
        """Sample a batch of subsequences with burn-in prefix.

        Returns a dict with the following numpy arrays:
            obs:              (batch, burn_in + seq_len, 11, 20, 10) float32
            actions:          (batch, burn_in + seq_len)              int64
            rewards_nstep:    (batch, seq_len)                       float32 — n-step returns
            next_obs:         (batch, seq_len, 11, 20, 10)           float32
            masks:            (batch, burn_in + seq_len, 400)        bool
            next_masks:       (batch, seq_len, 400)                  bool
            dones_nstep:      (batch, seq_len)                       bool
            burn_in_lengths:  (batch,)                               int32
            is_expert:        (batch,)                               bool
            indices:          (batch,)                               int32 — episode indices
            weights:          (batch,)                               float32 — IS weights
            valid_mask:       (batch, seq_len)                       bool — non-padded positions
        """
        assert self._size > 0, "Buffer is empty"
        self._sample_count += batch_size

        # Compute sampling probabilities from priorities
        priorities = self._priorities[: self._size]
        probs = priorities / priorities.sum()

        # Sample episode indices proportional to priority
        ep_indices = np.random.choice(self._size, size=batch_size, p=probs)

        # Importance sampling weights
        beta = min(
            self.beta_end,
            self.beta_start
            + (self.beta_end - self.beta_start)
            * self._sample_count
            / max(self.beta_anneal_steps, 1),
        )
        weights = (self._size * probs[ep_indices]) ** (-beta)
        weights = weights / weights.max()  # normalize

        total_len = self.burn_in_length + self.sequence_length
        obs_shape = self._episodes[ep_indices[0]]["obs"].shape[1:]  # (11, 20, 10)
        n_actions = self._episodes[ep_indices[0]]["masks"].shape[1]  # 400

        # Pre-allocate output arrays
        out_obs = np.zeros((batch_size, total_len, *obs_shape), dtype=np.float32)
        out_actions = np.zeros((batch_size, total_len), dtype=np.int64)
        out_rewards_nstep = np.zeros((batch_size, self.sequence_length), dtype=np.float32)
        out_next_obs = np.zeros(
            (batch_size, self.sequence_length, *obs_shape), dtype=np.float32
        )
        out_masks = np.zeros((batch_size, total_len, n_actions), dtype=bool)
        out_next_masks = np.zeros(
            (batch_size, self.sequence_length, n_actions), dtype=bool
        )
        out_dones_nstep = np.zeros((batch_size, self.sequence_length), dtype=bool)
        out_burn_in_lengths = np.zeros(batch_size, dtype=np.int32)
        out_is_expert = np.zeros(batch_size, dtype=bool)
        out_valid_mask = np.zeros((batch_size, self.sequence_length), dtype=bool)

        for i, ep_idx in enumerate(ep_indices):
            ep = self._episodes[ep_idx]
            ep_len = len(ep["obs"])

            # Pick a random start position for the training window
            # The training window starts after the burn-in
            # So we need burn_in + seq_len steps starting from some position
            # Ensure at least 1 training step is valid
            max_train_start = max(ep_len - 1, 0)
            train_start = np.random.randint(0, max_train_start + 1)

            # Burn-in region: [train_start - burn_in, train_start)
            burn_start = max(0, train_start - self.burn_in_length)
            actual_burn_in = train_start - burn_start

            # Copy burn-in prefix
            if actual_burn_in > 0:
                # Place burn-in at the end of the burn-in slot
                offset = self.burn_in_length - actual_burn_in
                out_obs[i, offset: self.burn_in_length] = ep["obs"][burn_start: train_start]
                out_actions[i, offset: self.burn_in_length] = ep["actions"][burn_start: train_start]
                out_masks[i, offset: self.burn_in_length] = ep["masks"][burn_start: train_start]

            out_burn_in_lengths[i] = actual_burn_in

            # Copy training window
            train_end = min(train_start + self.sequence_length, ep_len)
            actual_seq_len = train_end - train_start

            out_obs[i, self.burn_in_length: self.burn_in_length + actual_seq_len] = (
                ep["obs"][train_start: train_end]
            )
            out_actions[i, self.burn_in_length: self.burn_in_length + actual_seq_len] = (
                ep["actions"][train_start: train_end]
            )
            out_masks[i, self.burn_in_length: self.burn_in_length + actual_seq_len] = (
                ep["masks"][train_start: train_end]
            )
            out_valid_mask[i, :actual_seq_len] = True

            # Compute n-step returns and gather next observations
            for t in range(actual_seq_len):
                abs_t = train_start + t

                # N-step discounted return: R = sum_{k=0}^{n-1} gamma^k * r_{t+k}
                n_step_return = 0.0
                done_within_n = False
                effective_n = 0

                for k in range(n_step):
                    step_idx = abs_t + k
                    if step_idx >= ep_len:
                        break
                    n_step_return += (gamma ** k) * ep["rewards"][step_idx]
                    effective_n = k + 1
                    if ep["dones"][step_idx]:
                        done_within_n = True
                        break

                out_rewards_nstep[i, t] = n_step_return
                out_dones_nstep[i, t] = done_within_n

                # Next observation at t + n (or terminal)
                next_idx = min(abs_t + effective_n, ep_len - 1)
                out_next_obs[i, t] = ep["obs"][next_idx]
                out_next_masks[i, t] = ep["masks"][next_idx]

            # Mark expert episodes
            out_is_expert[i] = ep.get("source", "self") == "expert"

        return {
            "obs": out_obs,
            "actions": out_actions,
            "rewards_nstep": out_rewards_nstep,
            "next_obs": out_next_obs,
            "masks": out_masks,
            "next_masks": out_next_masks,
            "dones_nstep": out_dones_nstep,
            "burn_in_lengths": out_burn_in_lengths,
            "is_expert": out_is_expert,
            "indices": ep_indices.astype(np.int32),
            "weights": weights.astype(np.float32),
            "valid_mask": out_valid_mask,
        }

    def update_priorities(
        self,
        indices: np.ndarray,
        td_errors: np.ndarray,
    ) -> None:
        """Update episode priorities based on max absolute TD error.

        Args:
            indices:   (batch,) int — episode indices from sample()
            td_errors: (batch, seq_len) float — absolute TD errors per timestep
        """
        # Use max TD error across the sequence for each episode
        max_td = np.abs(td_errors).max(axis=-1)  # (batch,)
        for idx, td in zip(indices, max_td):
            self._priorities[idx] = max(float(td), self.eps) ** self.alpha

    def sample_expert_and_self(
        self,
        batch_size: int,
        expert_ratio: float,
        n_step: int = 5,
        gamma: float = 0.997,
    ) -> dict:
        """Sample a mixed batch with a target expert/self-play ratio.

        If there are not enough expert or self-play episodes, the ratio is
        adjusted to use whatever is available.

        Returns the same dict format as sample(), but with guaranteed
        expert_ratio fraction of expert episodes (approximately).
        """
        n_expert_target = max(1, int(batch_size * expert_ratio))
        n_self_target = batch_size - n_expert_target

        # Identify expert and self-play episode indices
        expert_indices = []
        self_indices = []
        for i in range(self._size):
            ep = self._episodes[i]
            if ep is not None:
                if ep.get("source", "self") == "expert":
                    expert_indices.append(i)
                else:
                    self_indices.append(i)

        # Adjust counts if not enough of either type
        if len(expert_indices) == 0:
            n_expert = 0
            n_self = batch_size
        elif len(self_indices) == 0:
            n_expert = batch_size
            n_self = 0
        else:
            n_expert = min(n_expert_target, batch_size)
            n_self = batch_size - n_expert

        # Sample from expert episodes
        expert_eps = np.array(expert_indices, dtype=np.int32)
        self_eps = np.array(self_indices, dtype=np.int32)

        selected = []
        if n_expert > 0 and len(expert_eps) > 0:
            expert_prios = self._priorities[expert_eps]
            expert_probs = expert_prios / expert_prios.sum()
            sel_e = np.random.choice(expert_eps, size=n_expert, p=expert_probs)
            selected.append(sel_e)

        if n_self > 0 and len(self_eps) > 0:
            self_prios = self._priorities[self_eps]
            self_probs = self_prios / self_prios.sum()
            sel_s = np.random.choice(self_eps, size=n_self, p=self_probs)
            selected.append(sel_s)

        if not selected:
            # Fallback: uniform sample from everything
            return self.sample(batch_size, n_step, gamma)

        ep_indices = np.concatenate(selected)
        # Shuffle to mix expert and self-play
        np.random.shuffle(ep_indices)

        # Now build the batch using the same logic as sample() but with
        # pre-selected episode indices
        return self._build_batch(ep_indices, n_step, gamma)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_batch(
        self,
        ep_indices: np.ndarray,
        n_step: int,
        gamma: float,
    ) -> dict:
        """Build a batch from pre-selected episode indices."""
        batch_size = len(ep_indices)
        self._sample_count += batch_size

        # IS weights
        priorities = self._priorities[: self._size]
        probs = priorities / priorities.sum()

        beta = min(
            self.beta_end,
            self.beta_start
            + (self.beta_end - self.beta_start)
            * self._sample_count
            / max(self.beta_anneal_steps, 1),
        )
        weights = (self._size * probs[ep_indices]) ** (-beta)
        weights = weights / weights.max()

        total_len = self.burn_in_length + self.sequence_length
        obs_shape = self._episodes[ep_indices[0]]["obs"].shape[1:]
        n_actions = self._episodes[ep_indices[0]]["masks"].shape[1]

        out_obs = np.zeros((batch_size, total_len, *obs_shape), dtype=np.float32)
        out_actions = np.zeros((batch_size, total_len), dtype=np.int64)
        out_rewards_nstep = np.zeros((batch_size, self.sequence_length), dtype=np.float32)
        out_next_obs = np.zeros(
            (batch_size, self.sequence_length, *obs_shape), dtype=np.float32
        )
        out_masks = np.zeros((batch_size, total_len, n_actions), dtype=bool)
        out_next_masks = np.zeros(
            (batch_size, self.sequence_length, n_actions), dtype=bool
        )
        out_dones_nstep = np.zeros((batch_size, self.sequence_length), dtype=bool)
        out_burn_in_lengths = np.zeros(batch_size, dtype=np.int32)
        out_is_expert = np.zeros(batch_size, dtype=bool)
        out_valid_mask = np.zeros((batch_size, self.sequence_length), dtype=bool)

        for i, ep_idx in enumerate(ep_indices):
            ep = self._episodes[ep_idx]
            ep_len = len(ep["obs"])

            max_train_start = max(ep_len - 1, 0)
            train_start = np.random.randint(0, max_train_start + 1)

            burn_start = max(0, train_start - self.burn_in_length)
            actual_burn_in = train_start - burn_start

            if actual_burn_in > 0:
                offset = self.burn_in_length - actual_burn_in
                out_obs[i, offset: self.burn_in_length] = ep["obs"][burn_start: train_start]
                out_actions[i, offset: self.burn_in_length] = ep["actions"][burn_start: train_start]
                out_masks[i, offset: self.burn_in_length] = ep["masks"][burn_start: train_start]

            out_burn_in_lengths[i] = actual_burn_in

            train_end = min(train_start + self.sequence_length, ep_len)
            actual_seq_len = train_end - train_start

            out_obs[i, self.burn_in_length: self.burn_in_length + actual_seq_len] = (
                ep["obs"][train_start: train_end]
            )
            out_actions[i, self.burn_in_length: self.burn_in_length + actual_seq_len] = (
                ep["actions"][train_start: train_end]
            )
            out_masks[i, self.burn_in_length: self.burn_in_length + actual_seq_len] = (
                ep["masks"][train_start: train_end]
            )
            out_valid_mask[i, :actual_seq_len] = True

            for t in range(actual_seq_len):
                abs_t = train_start + t
                n_step_return = 0.0
                done_within_n = False
                effective_n = 0

                for k in range(n_step):
                    step_idx = abs_t + k
                    if step_idx >= ep_len:
                        break
                    n_step_return += (gamma ** k) * ep["rewards"][step_idx]
                    effective_n = k + 1
                    if ep["dones"][step_idx]:
                        done_within_n = True
                        break

                out_rewards_nstep[i, t] = n_step_return
                out_dones_nstep[i, t] = done_within_n

                next_idx = min(abs_t + effective_n, ep_len - 1)
                out_next_obs[i, t] = ep["obs"][next_idx]
                out_next_masks[i, t] = ep["masks"][next_idx]

            out_is_expert[i] = ep.get("source", "self") == "expert"

        return {
            "obs": out_obs,
            "actions": out_actions,
            "rewards_nstep": out_rewards_nstep,
            "next_obs": out_next_obs,
            "masks": out_masks,
            "next_masks": out_next_masks,
            "dones_nstep": out_dones_nstep,
            "burn_in_lengths": out_burn_in_lengths,
            "is_expert": out_is_expert,
            "indices": ep_indices.astype(np.int32),
            "weights": weights.astype(np.float32),
            "valid_mask": out_valid_mask,
        }
