import numpy as np
import trackio
from stable_baselines3.common.callbacks import BaseCallback


class TrackioCallback(BaseCallback):
    def __init__(
        self,
        project: str = "battleship-rl",
        space_id: str | None = None,
        log_freq: int = 1000,
        config: dict | None = None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.project = project
        self.space_id = space_id
        self.log_freq = log_freq
        self.config = config or {}
        self._episode_rewards = []
        self._episode_shots = []

    def _on_training_start(self) -> None:
        init_kwargs = {
            "project": self.project,
            "config": self.config,
        }
        if self.space_id:
            init_kwargs["space_id"] = self.space_id
        trackio.init(**init_kwargs)
        if self.verbose:
            print(f"Trackio initialized: project={self.project}")

    def _on_step(self) -> bool:
        # Collect completed episode stats 
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        if dones is not None:
            for idx, done in enumerate(dones):
                if done and idx < len(infos):
                    info = infos[idx]
                    if "episode" in info:
                        self._episode_rewards.append(info["episode"]["r"])
                    if "total_shots" in info:
                        self._episode_shots.append(info["total_shots"])

        # Log at configured frequency
        if self.num_timesteps % self.log_freq == 0 and self._episode_rewards:
            log_data = {
                "timestep": self.num_timesteps,
            }

            if self._episode_rewards:
                log_data["mean_reward"] = float(np.mean(self._episode_rewards[-100:]))
            if self._episode_shots:
                log_data["mean_shots"] = float(np.mean(self._episode_shots[-100:]))
                log_data["episodes_completed"] = len(self._episode_shots)

            # SB3 logger values 
            if hasattr(self.model, "logger") and hasattr(self.model.logger, "name_to_value"):
                for key, val in self.model.logger.name_to_value.items():
                    safe_key = key.replace("/", "_")
                    log_data[safe_key] = val

            # Current learning rate
            if hasattr(self.model, "lr_schedule"):
                progress = 1.0 - self.num_timesteps / self.model._total_timesteps
                log_data["learning_rate"] = self.model.lr_schedule(max(progress, 0.0))

            trackio.log(log_data)

        return True

    def _on_training_end(self) -> None:
        trackio.finish()
        if self.verbose:
            print("Trackio run finished.")
