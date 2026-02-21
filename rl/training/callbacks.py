import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

class BattleshipMetricsCallback(BaseCallback):
    def __init__(self,eval_freq=1000, n_eval_games =100, verbose=0):
        super(BattleshipMetricsCallback, self).__init__(verbose)
        self.eval_freq = eval_freq
        self.n_eval_games = n_eval_games
        self.episode_shots = []

    def _on_step(self) -> bool:
        for idx,done in enumerate(self.locals.get("done",[])):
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
