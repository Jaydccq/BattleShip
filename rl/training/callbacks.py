import time

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class EntropyCoefficientCallback(BaseCallback):

    def __init__(self, ent_coef_initial: float = 0.01,
                 ent_coef_final: float = 0.001, verbose: int = 0):
        super().__init__(verbose)
        self.ent_coef_initial = ent_coef_initial
        self.ent_coef_final = ent_coef_final

    def _on_step(self) -> bool:
        total = self.model._total_timesteps
        progress = self.num_timesteps / total if total > 0 else 1.0
        progress = min(progress, 1.0)
        import math
        cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))
        new_ent_coef = self.ent_coef_final + (
            self.ent_coef_initial - self.ent_coef_final
        ) * cosine_factor
        self.model.ent_coef = new_ent_coef
        if self.num_timesteps % 10000 == 0:
            self.logger.record("train/ent_coef", new_ent_coef)
        return True


class BattleshipMetricsCallback(BaseCallback):
    def __init__(self, eval_freq=1000, n_eval_games=100, verbose=0):
        super(BattleshipMetricsCallback, self).__init__(verbose)
        self.eval_freq = eval_freq
        self.n_eval_games = n_eval_games
        self.episode_shots = []
        self.episode_sonars = []

    def _on_step(self) -> bool:
        done_values = self.locals.get("dones", self.locals.get("done", []))
        if done_values is None:
            done_iterable = []
        elif isinstance(done_values, (bool, np.bool_)):
            done_iterable = [bool(done_values)]
        else:
            done_array = np.asarray(done_values)
            done_iterable = (
                [bool(done_array.item())]
                if done_array.ndim == 0
                else done_array.flatten().tolist()
            )

        for idx, done in enumerate(done_iterable):
            if done:
                infos = self.locals.get("infos", [])
                if idx < len(infos) and "total_shots" in infos[idx]:
                    self.episode_shots.append(infos[idx]["total_shots"])
                if idx < len(infos) and "total_sonars" in infos[idx]:
                    self.episode_sonars.append(infos[idx]["total_sonars"])

        if self.num_timesteps % self.eval_freq == 0 and self.episode_shots:
            recent_shots = self.episode_shots[-self.n_eval_games:]
            mean_shots = np.mean(recent_shots)
            self.logger.record("battleship/avg_shots_to_win", mean_shots)
            self.logger.record("battleship/episodes_completed", len(self.episode_shots))

            if self.episode_sonars:
                recent_sonars = self.episode_sonars[-self.n_eval_games:]
                mean_sonars = np.mean(recent_sonars)
                self.logger.record("battleship/avg_sonars_used", mean_sonars)

            if self.verbose:
                sonar_str = ""
                if self.episode_sonars:
                    recent_sonars = self.episode_sonars[-self.n_eval_games:]
                    sonar_str = f", avg sonars = {np.mean(recent_sonars):.1f}"
                print(
                    f"  [Step {self.num_timesteps}] "
                    f"avg shots = {mean_shots:.1f}"
                    f"{sonar_str} "
                    f"(over {len(recent_shots)} recent games)"
                )

        return True


class TimeBudgetCallback(BaseCallback):
    def __init__(self, max_seconds: float, verbose: int = 0):
        super().__init__(verbose)
        self.max_seconds = max_seconds
        self.start_time = 0.0
        self.elapsed_seconds = 0.0
        self.stop_triggered = False

    def _on_training_start(self) -> None:
        self.start_time = time.monotonic()
        self.elapsed_seconds = 0.0
        self.stop_triggered = False

    def _on_step(self) -> bool:
        self.elapsed_seconds = time.monotonic() - self.start_time
        if self.elapsed_seconds < self.max_seconds:
            return True

        self.stop_triggered = True
        if self.verbose:
            print(
                f"Stopping training after {self.elapsed_seconds:.1f}s "
                f"(budget: {self.max_seconds:.1f}s)"
            )
        return False
