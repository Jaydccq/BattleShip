"""One DAgger training step: merge shards, train, evaluate."""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import gymnasium as gym
import battleship_env
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

def _mask_fn(env):
    return env.unwrapped.action_masks()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--expert_path", required=True)
    p.add_argument("--shard_dir", required=True)
    p.add_argument("--round_id", type=int, required=True)
    p.add_argument("--model_path", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--eval_seed", type=int, default=90000)
    args = p.parse_args()

    # Load expert
    init = np.load(args.expert_path)
    expert_obs = init['obs']
    expert_acts = init['expert_action']
    expert_hm = init['heatmap']
    phase = init['phase']
    expert_w = np.ones(len(phase), dtype=np.float32)
    expert_w[phase == 2] = 2.0
    expert_w[phase == 0] = 1.5

    all_obs = [expert_obs]
    all_acts = [expert_acts]
    all_hm = [expert_hm]
    all_w = [expert_w]
    total_new = 0
    all_shots = []

    prefix = f"round{args.round_id}_"
    for f in sorted(os.listdir(args.shard_dir)):
        if f.startswith(prefix) and f.endswith('.npz'):
            d = np.load(os.path.join(args.shard_dir, f))
            if 'obs' in d:
                all_obs.append(d['obs'])
                all_acts.append(d['acts'])
                all_hm.append(d['hm'])
                all_w.append(d['w'])
                total_new += len(d['obs'])
            if 'shots' in d:
                all_shots.extend(d['shots'].tolist())

    cat_obs = np.concatenate(all_obs)
    cat_acts = np.concatenate(all_acts)
    cat_hm = np.concatenate(all_hm)
    cat_w = np.concatenate(all_w)

    learner_mean = np.mean(all_shots) if all_shots else 0
    print(f"  +{total_new} disagreements (total {len(cat_obs)}), learner={learner_mean:.1f}")

    # Soft targets
    n = len(cat_acts)
    soft = np.zeros((n, 400), dtype=np.float32)
    fire = cat_acts < 200
    sonar = ~fire
    if fire.any():
        hm = cat_hm[fire] / 2.0
        hm = hm - hm.max(axis=1, keepdims=True)
        e = np.exp(hm)
        dist = e / e.sum(axis=1, keepdims=True)
        oh = np.zeros_like(dist)
        oh[np.arange(fire.sum()), cat_acts[fire]] = 1.0
        soft[fire, :200] = 0.7 * dist + 0.3 * oh
    if sonar.any():
        idx = np.where(sonar)[0]
        soft[idx, cat_acts[sonar]] = 1.0

    # Train
    model = MaskablePPO.load(args.model_path, device='cuda')
    policy = model.policy.to('cuda')
    policy.train()
    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=5e-6)
    ce = nn.CrossEntropyLoss(reduction='none')

    ds = TensorDataset(
        torch.tensor(cat_obs, dtype=torch.float32),
        torch.tensor(cat_acts, dtype=torch.long),
        torch.tensor(soft, dtype=torch.float32),
        torch.tensor(cat_w, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=2048, shuffle=True, pin_memory=True)

    for _ in range(3):
        for ob, ac, sf, wt in loader:
            ob, ac, sf, wt = ob.to('cuda'), ac.to('cuda'), sf.to('cuda'), wt.to('cuda')
            feat = policy.extract_features(ob, policy.features_extractor)
            lat, _ = policy.mlp_extractor(feat)
            logits = policy.action_net(lat)
            hard = (ce(logits, ac) * wt).mean()
            soft_l = F.kl_div(F.log_softmax(logits, dim=1), sf, reduction='batchmean')
            loss = 0.3 * hard + 0.7 * soft_l
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

    acc = 0
    total = 0
    for ob, ac, sf, wt in loader:
        ob, ac = ob.to('cuda'), ac.to('cuda')
        with torch.no_grad():
            feat = policy.extract_features(ob, policy.features_extractor)
            lat, _ = policy.mlp_extractor(feat)
            logits = policy.action_net(lat)
            acc += (logits.argmax(1) == ac).sum().item()
            total += len(ac)
    print(f"  Train: acc={acc/total*100:.1f}%")
    model.save(args.model_path)

    # Eval
    shots = []
    for ep in range(50):
        env = gym.make('BattleshipV2-v0', fire_only=False, enemy_move_prob=0.0, enemy_move_max=0)
        env = ActionMasker(env, _mask_fn)
        obs, _ = env.reset(seed=args.eval_seed + ep)
        done = False
        while not done:
            masks = env.unwrapped.action_masks()
            action, _ = model.predict(obs, deterministic=True, action_masks=masks)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        shots.append(info['total_shots'])
        env.close()
    s = np.array(shots)
    mean_s = s.mean()
    print(f"  Eval: mean={mean_s:.1f}, med={np.median(s):.0f}, <100={np.sum(s<100)}/50")

    best_path = os.path.join(args.save_dir, "best_shots.txt")
    best = 999
    if os.path.exists(best_path):
        best = float(open(best_path).read().strip())
    if mean_s < best:
        print(f"  >>> BEST: {mean_s:.1f}")
        model.save(os.path.join(args.save_dir, "dagger_best"))
        with open(best_path, 'w') as f:
            f.write(str(mean_s))

if __name__ == "__main__":
    main()
