"""DAgger collection worker: play N games, save disagreement data."""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn.functional as F
import gymnasium as gym
import battleship_env
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from agents.mc_solver import MCSolver

def _mask_fn(env):
    return env.unwrapped.action_masks()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--n_games", type=int, default=25)
    p.add_argument("--mc_samples", type=int, default=2000)
    p.add_argument("--seed_base", type=int, default=0)
    p.add_argument("--conf_thresh", type=float, default=0.15)
    p.add_argument("--out_path", required=True)
    args = p.parse_args()

    model = MaskablePPO.load(args.model_path, device="cpu")
    model.policy.set_training_mode(False)
    solver = MCSolver(n_samples=args.mc_samples)

    obs_buf, act_buf, hm_buf, w_buf = [], [], [], []
    shots_list = []

    for ep in range(args.n_games):
        env = gym.make('BattleshipV2-v0', fire_only=False,
                       enemy_move_prob=0.0, enemy_move_max=0)
        env = ActionMasker(env, _mask_fn)
        obs, _ = env.reset(seed=args.seed_base + ep)
        solver.reset()
        done = False
        while not done:
            masks = env.unwrapped.action_masks()
            with torch.no_grad():
                obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                policy = model.policy
                feat = policy.extract_features(obs_t, policy.features_extractor)
                lat, _ = policy.mlp_extractor(feat)
                logits = policy.action_net(lat).squeeze(0)
                mask_t = torch.tensor(masks, dtype=torch.bool)
                logits[~mask_t] = -1e8
                probs = F.softmax(logits, dim=0)
                learner_act = int(probs.argmax())
                learner_conf = float(probs[learner_act])

            expert_act, info = solver.act_with_info(obs)
            hm = np.array(info["heatmap"], dtype=np.float32)
            mx = hm.max()
            if mx > 0:
                hm /= mx

            if (learner_act != expert_act) or (learner_conf < args.conf_thresh):
                obs_buf.append(obs.copy())
                act_buf.append(expert_act)
                hm_buf.append(hm)
                has_hits = obs[0].max() > 0.5 and not np.all(obs[3][obs[0] > 0.5] > 0.5)
                w_buf.append(2.0 if has_hits else 1.0)

            obs, _, terminated, truncated, step_info = env.step(learner_act)
            solver.update(learner_act, obs, 0, step_info)
            done = terminated or truncated
        shots_list.append(step_info.get("total_shots", 0))
        env.close()

    if obs_buf:
        np.savez_compressed(args.out_path,
            obs=np.array(obs_buf, dtype=np.float32),
            acts=np.array(act_buf, dtype=np.int64),
            hm=np.array(hm_buf, dtype=np.float32),
            w=np.array(w_buf, dtype=np.float32),
            shots=np.array(shots_list, dtype=np.int32))

if __name__ == "__main__":
    main()
