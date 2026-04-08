"""
Parallel DAgger for Battleship.

Collection uses multiprocessing.Pool: 32 workers each run game + MC solver.
Each worker loads model on CPU, runs one game, returns disagreement states.
Training on GPU after collection.

This gives ~32x speedup on collection vs serial version.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _mask_fn(env):
    return env.unwrapped.action_masks()


# ── Per-worker persistent state (loaded once via initializer) ─────
_worker_model = None
_worker_solver = None
_worker_mc_samples = None


def _init_worker(model_path, mc_samples):
    """Called once per worker process at Pool startup."""
    global _worker_model, _worker_solver, _worker_mc_samples
    import gymnasium as gym
    import battleship_env  # noqa
    from sb3_contrib import MaskablePPO
    from agents.mc_solver import MCSolver

    _worker_model = MaskablePPO.load(model_path, device="cpu")
    _worker_model.policy.eval()
    _worker_solver = MCSolver(n_samples=mc_samples)
    _worker_mc_samples = mc_samples


def _play_one_game(args):
    """Worker: play one game, return disagreement data."""
    seed, conf_thresh = args

    global _worker_model, _worker_solver
    import gymnasium as gym
    import battleship_env  # noqa
    from sb3_contrib.common.wrappers import ActionMasker

    model = _worker_model
    solver = _worker_solver

    env = gym.make('BattleshipV2-v0', fire_only=False,
                    enemy_move_prob=0.0, enemy_move_max=0)
    env = ActionMasker(env, _mask_fn)

    obs, _ = env.reset(seed=seed)
    solver.reset()
    done = False
    obs_buf, act_buf, hm_buf, w_buf = [], [], [], []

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

        if (learner_act != expert_act) or (learner_conf < conf_thresh):
            obs_buf.append(obs.copy())
            act_buf.append(expert_act)
            hm_buf.append(hm)
            has_hits = obs[0].max() > 0.5 and not np.all(obs[3][obs[0] > 0.5] > 0.5)
            w_buf.append(2.0 if has_hits else 1.0)

        obs, _, terminated, truncated, step_info = env.step(learner_act)
        solver.update(learner_act, obs, 0, step_info)
        done = terminated or truncated

    env.close()
    shots = step_info.get("total_shots", 0)

    if not obs_buf:
        return None, shots
    return {
        "obs": np.array(obs_buf, dtype=np.float32),
        "acts": np.array(act_buf, dtype=np.int64),
        "hm": np.array(hm_buf, dtype=np.float32),
        "w": np.array(w_buf, dtype=np.float32),
    }, shots


def collect_parallel(model_path, n_games, seed_base, mc_samples, conf_thresh, n_workers):
    tasks = [(seed_base + i, conf_thresh) for i in range(n_games)]
    all_obs, all_acts, all_hm, all_w, shots = [], [], [], [], []
    with Pool(processes=n_workers,
              initializer=_init_worker,
              initargs=(model_path, mc_samples)) as pool:
        for data, s in pool.map(_play_one_game, tasks):
            shots.append(s)
            if data is not None:
                all_obs.append(data["obs"])
                all_acts.append(data["acts"])
                all_hm.append(data["hm"])
                all_w.append(data["w"])
    if not all_obs:
        return None, None, None, None, shots
    return np.concatenate(all_obs), np.concatenate(all_acts), np.concatenate(all_hm), np.concatenate(all_w), shots


def build_soft_target(heatmap, expert_action, temperature=2.0):
    n = len(expert_action)
    soft = np.zeros((n, 400), dtype=np.float32)
    fire = expert_action < 200
    sonar = ~fire
    if fire.any():
        hm = heatmap[fire] / max(temperature, 0.01)
        hm = hm - hm.max(axis=1, keepdims=True)
        e = np.exp(hm)
        dist = e / e.sum(axis=1, keepdims=True)
        oh = np.zeros_like(dist)
        oh[np.arange(fire.sum()), expert_action[fire]] = 1.0
        soft[fire, :200] = 0.7 * dist + 0.3 * oh
    if sonar.any():
        idx = np.where(sonar)[0]
        soft[idx, expert_action[sonar]] = 1.0
    return soft


def train_epoch(policy, loader, optimizer, freeze_cnn, device):
    policy.train()
    if freeze_cnn:
        policy.features_extractor.eval()
    ce = nn.CrossEntropyLoss(reduction='none')
    tot_loss, correct, total = 0.0, 0, 0
    for ob, ac, sf, wt in loader:
        ob, ac, sf, wt = ob.to(device), ac.to(device), sf.to(device), wt.to(device)
        if freeze_cnn:
            with torch.no_grad():
                feat = policy.extract_features(ob, policy.features_extractor)
        else:
            feat = policy.extract_features(ob, policy.features_extractor)
        lat, _ = policy.mlp_extractor(feat)
        logits = policy.action_net(lat)
        hard = (ce(logits, ac) * wt).mean()
        soft = F.kl_div(F.log_softmax(logits, dim=1), sf, reduction='batchmean')
        loss = 0.3 * hard + 0.7 * soft
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        tot_loss += loss.item() * len(ac)
        correct += (logits.argmax(1) == ac).sum().item()
        total += len(ac)
    return tot_loss / total, correct / total * 100


def run_eval(model, n=100, seed=9000):
    import gymnasium as gym
    import battleship_env
    from sb3_contrib.common.wrappers import ActionMasker
    shots, sonars = [], []
    for ep in range(n):
        env = gym.make('BattleshipV2-v0', fire_only=False, enemy_move_prob=0.0, enemy_move_max=0)
        env = ActionMasker(env, _mask_fn)
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            masks = env.unwrapped.action_masks()
            action, _ = model.predict(obs, deterministic=True, action_masks=masks)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        shots.append(info["total_shots"])
        sonars.append(info["total_sonars"])
        env.close()
    return np.array(shots), np.array(sonars)


def main(
    model_path, expert_data_path, save_dir,
    n_rounds=15, games_per_round=200, epochs_per_round=5,
    batch_size=2048, lr=1e-4, mc_samples=1000, temperature=2.0,
    confidence_threshold=0.3, freeze_cnn=True, device="auto", n_workers=32,
):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(save_dir, exist_ok=True)
    tmp_model = os.path.join(save_dir, "_current")

    # Load initial data
    print("Loading initial expert data...")
    init = np.load(expert_data_path)
    all_obs = [init["obs"]]
    all_acts = [init["expert_action"]]
    all_hm = [init["heatmap"]]
    ph = init["phase"]
    iw = np.ones(len(ph), dtype=np.float32)
    iw[ph == 2] = 2.0; iw[ph == 0] = 1.5
    all_w = [iw]
    print(f"  Initial: {len(all_obs[0])} steps")

    # Load model
    from sb3_contrib import MaskablePPO
    print(f"Loading model from {model_path}...")
    model = MaskablePPO.load(model_path, device=device)
    policy = model.policy.to(device)
    if freeze_cnn:
        for p in policy.features_extractor.parameters():
            p.requires_grad_(False)
    optimizer = torch.optim.Adam(
        [p for p in policy.parameters() if p.requires_grad], lr=lr)

    # Init eval
    shots, _ = run_eval(model, 50, 9000)
    best = shots.mean()
    print(f"[Init] mean={best:.1f}, med={np.median(shots):.0f}, <100={np.sum(shots<100)}/50")
    print(f"Config: {n_workers} workers, {games_per_round} games/round, mc={mc_samples}")
    print("=" * 70)

    for rnd in range(1, n_rounds + 1):
        t0 = time.time()
        print(f"\n--- Round {rnd}/{n_rounds} ---")

        # Save for workers
        model.save(tmp_model)

        # Parallel collect
        tc = time.time()
        no, na, nh, nw, gs = collect_parallel(
            tmp_model, games_per_round, 10000 + rnd * 10000,
            mc_samples, confidence_threshold, n_workers)
        dtc = time.time() - tc
        lmean = np.mean(gs) if gs else 0
        print(f"  Collect: {dtc:.0f}s ({games_per_round} games), learner={lmean:.1f}")

        if no is not None:
            nb = sum(len(o) for o in all_obs)
            all_obs.append(no); all_acts.append(na)
            all_hm.append(nh); all_w.append(nw)
            na2 = sum(len(o) for o in all_obs)
            print(f"  +{len(no)} disagreements ({nb}->{na2})")
        else:
            na2 = sum(len(o) for o in all_obs)
            print(f"  No disagreements ({na2})")

        # Train
        tt = time.time()
        co = np.concatenate(all_obs)
        ca = np.concatenate(all_acts)
        ch = np.concatenate(all_hm)
        cw = np.concatenate(all_w)
        sf = build_soft_target(ch, ca, temperature)
        ds = TensorDataset(
            torch.tensor(co, dtype=torch.float32), torch.tensor(ca, dtype=torch.long),
            torch.tensor(sf, dtype=torch.float32), torch.tensor(cw, dtype=torch.float32))
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, pin_memory=True)
        for _ in range(epochs_per_round):
            loss, acc = train_epoch(policy, loader, optimizer, freeze_cnn, device)
        dtt = time.time() - tt
        print(f"  Train: {dtt:.0f}s, loss={loss:.4f}, acc={acc:.1f}%")

        # Eval
        # Fixed seed 9000 (same as init) so per-round mean is apple-to-apple
        # across rounds and best-tracking reflects real improvement, not luck.
        shots, sonars = run_eval(model, 50, 9000)
        ms = shots.mean()
        print(f"  Eval: mean={ms:.1f}, med={np.median(shots):.0f}, "
              f"<100={np.sum(shots<100)}/50, sonar={sonars.mean():.1f}")
        if ms < best:
            best = ms
            model.save(os.path.join(save_dir, "dagger_best"))
            print(f"  >>> BEST: {ms:.1f}")
        print(f"  Total: {time.time()-t0:.0f}s")

    model.save(os.path.join(save_dir, "dagger_final"))
    if os.path.exists(tmp_model + ".zip"):
        os.remove(tmp_model + ".zip")

    print("\n" + "=" * 70)
    shots, sonars = run_eval(model, 200, 20000)
    print(f"Final (200): mean={shots.mean():.1f}, med={np.median(shots):.0f}, "
          f"min={shots.min()}, max={shots.max()}")
    print(f"<100: {np.sum(shots<100)}/200 ({np.mean(shots<100)*100:.0f}%), "
          f"sonar={sonars.mean():.1f}, best={best:.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="/root/autodl-tmp/bc_expert_v1/bc_model")
    p.add_argument("--expert_data_path", default="/root/autodl-tmp/expert_data_static_1k.npz")
    p.add_argument("--save_dir", default="/root/autodl-tmp/dagger_v2")
    p.add_argument("--n_rounds", type=int, default=15)
    p.add_argument("--games_per_round", type=int, default=200)
    p.add_argument("--epochs_per_round", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--mc_samples", type=int, default=1000)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--confidence_threshold", type=float, default=0.3)
    p.add_argument("--freeze_cnn", action="store_true", default=True)
    p.add_argument("--no_freeze_cnn", action="store_false", dest="freeze_cnn")
    p.add_argument("--device", default="auto")
    p.add_argument("--n_workers", type=int, default=32)
    args = p.parse_args()
    main(**vars(args))
