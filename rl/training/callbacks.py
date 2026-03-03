import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class EntropyCoefficientCallback(BaseCallback):
    """Linearly anneals ent_coef from initial value to ent_coef_final over training."""

    def __init__(self, ent_coef_initial: float = 0.01,
                 ent_coef_final: float = 0.001, verbose: int = 0):
        super().__init__(verbose)
        self.ent_coef_initial = ent_coef_initial
        self.ent_coef_final = ent_coef_final

    def _on_step(self) -> bool:
        total = self.model._total_timesteps
        progress = self.num_timesteps / total if total > 0 else 1.0
        progress = min(progress, 1.0)
        new_ent_coef = self.ent_coef_initial + (
            self.ent_coef_final - self.ent_coef_initial
        ) * progress
        self.model.ent_coef = new_ent_coef
        if self.num_timesteps % 10000 == 0:
            self.logger.record("train/ent_coef", new_ent_coef)
        return True


class BattleshipMetricsCallback(BaseCallback):
    def __init__(self,eval_freq=1000, n_eval_games =100, verbose=0):
        super(BattleshipMetricsCallback, self).__init__(verbose)
        self.eval_freq = eval_freq
        self.n_eval_games = n_eval_games
        self.episode_shots = []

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

        for idx,done in enumerate(done_iterable):
            if done:
                infos = self.locals.get("infos",[])
                if idx< len(infos) and "total_shots" in infos[idx]:
                    self.episode_shots.append(infos[idx]["total_shots"])

        if self.num_timesteps % self.eval_freq == 0 and self.episode_shots != []:
            recent = self.episode_shots[-self.n_eval_games:]
            mean_shots = np.mean(recent)
            self.logger.record("battleship/avg_shots_to_win", mean_shots)
            self.logger.record("battleship/episodes_completed",len(self.episode_shots))
            if self.verbose:
                print(
                    f"  [Step {self.num_timesteps}] "
                    f"avg shots = {mean_shots:.1f} "
                    f"(over {len(recent)} recent games)"
                )

        return True
