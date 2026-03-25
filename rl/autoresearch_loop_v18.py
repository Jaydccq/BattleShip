"""
Autoresearch v18 — RL with sonar-constrained occupancy observation.

Key change: env._get_occupancy() now treats sonar-density=0 areas as blocked.
This gives the model strictly better information without changing the action space.
The model already uses sonar (3/game) — now the occupancy channel reflects sonar
results, so "fire at highest occupancy" automatically exploits sonar.

Also includes:
- reward_sonar_overlap penalty (v16 env change)
- Fast vectorized occupancy (belief_fast.py, 6.4x speedup)

Queue:
  v18_01: v16_sonar_fix, 25M, cosine, lr=1e-5, seed=42
  v18_02: v16_control (no adjacency), 25M, cosine, lr=1e-5, seed=42
  v18_03: v16_sonar_fix, 25M, cosine, lr=5e-6, seed=51 (lower LR)
  v18_04: Best -> continue 15M, lr=3e-6, seed=42
"""
import os
import re
import subprocess
import time

AUTODL_ROOT = "/root/autodl-tmp"
REPO_ROOT = "/root/autodl-tmp/BattleShip"
RL_DIR = os.path.join(REPO_ROOT, "rl")
PYTHON = "/root/miniconda3/bin/python3"
RESULTS_TSV = os.path.join(RL_DIR, "results_v18.tsv")

BEST_SHOTS_INIT = 114.08
BASELINE_INIT = AUTODL_ROOT + "/autoresearch_v11_03/best_model/best_model"

QUEUE = [
    # (tag, preset, lr, n_epochs, clip, ent, ent_final, sched, seed, total_ts)
    ("v18_01", "v16_sonar_fix",  "1e-5", 6, "0.05", "0.002", "0.001", "cosine", 42, 25_000_000),
    ("v18_02", "v16_control",    "1e-5", 6, "0.05", "0.002", "0.001", "cosine", 42, 25_000_000),
    ("v18_03", "v16_sonar_fix",  "5e-6", 6, "0.05", "0.002", "0.001", "cosine", 51, 25_000_000),
    ("v18_04", "v16_sonar_fix",  "3e-6", 8, "0.03", "0.001", "0.0005","cosine", 42, 15_000_000),
]


def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def sh(cmd, timeout=120):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.stdout.strip(), r.stderr.strip()


def kill_all_training():
    sh("pkill -9 -f 'training.train' 2>/dev/null || true", timeout=15)
    sh("pkill -9 -f 'resource_tracker' 2>/dev/null || true", timeout=15)
    sh("pkill -9 -f 'forkserver' 2>/dev/null || true", timeout=15)
    time.sleep(8)


def record(tag, shots, time_min, status, desc):
    row = "\t".join([str(round(shots or 0, 2)), str(round(time_min, 1)), status, desc])
    with open(RESULTS_TSV, "a") as f:
        f.write(row + "\n")
    log(f"  Recorded: {row}")


def run_exp(tag, preset, lr, ne, clip, ent, ent_final, sched, seed,
            total_ts, baseline, best):
    log("")
    log("=" * 70)
    log(f"Exp: {tag}  preset={preset} lr={lr} ent={ent} seed={seed}")
    log(f"  total_ts={total_ts}  baseline={baseline}  current_best={best}")

    kill_all_training()

    run_log = f"{AUTODL_ROOT}/run_{tag}.log"
    model_dir = f"{AUTODL_ROOT}/autoresearch_{tag}"
    log_dir = f"{AUTODL_ROOT}/autoresearch_logs/{tag}"
    sh(f"mkdir -p {model_dir} {log_dir}")
    sh(f"true > {run_log}")

    cmd_parts = [
        PYTHON, "-m", "training.train",
        "--load_model", baseline,
        "--total_timesteps", str(total_ts),
        "--max_wall_time_seconds", "0",
        "--n_envs", "128",
        "--n_steps", "1024",
        "--batch_size", "8192",
        "--n_epochs", str(ne),
        "--gamma", "0.995",
        "--clip_range", clip,
        "--lr", lr,
        "--ent_coef", ent,
        "--ent_coef_final", ent_final,
        "--reward_preset", preset,
        "--lr_schedule", sched,
        "--eval_freq", "50000",
        "--n_eval_episodes", "50",
        "--use_reward_norm",
        "--no_fire_only",
        "--enemy_move_prob", "0.02",
        "--enemy_move_max", "3",
        "--seed", str(seed),
        "--use_subproc",
        "--progress_bar",
        "--model_dir", model_dir,
        "--log_dir", log_dir,
    ]
    train_cmd = " ".join(cmd_parts)
    launch_script = f"/tmp/v18_launch_{tag}.sh"
    lines = [
        "#!/usr/bin/env bash",
        "set -e",
        "ulimit -n 65536",
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "export HF_ENDPOINT=https://hf-mirror.com",
        "export PYTHONUNBUFFERED=1",
        f"cd {RL_DIR}",
        f"{train_cmd} >> {run_log} 2>&1",
    ]
    with open(launch_script, "w") as f:
        f.write("\n".join(lines) + "\n")
    sh(f"chmod +x {launch_script}")
    sh(f"nohup bash {launch_script} > /dev/null 2>&1 &")
    time.sleep(20)

    out, _ = sh("pgrep -f 'training.train' | sort -n | head -1")
    pid = out.strip()
    log(f"  PID={pid}")
    if not pid:
        log(f"  FAILED TO START — check {run_log}")
        record(tag, 0, 0, "crash", f"{tag}: no pid")
        return best, baseline

    max_wait_min = int(total_ts / 600 / 60 * 1.3) + 30
    log(f"  Polling every 60s (max {max_wait_min}min)...")
    for i in range(max_wait_min + 1):
        time.sleep(60)
        out, _ = sh(f"test -e /proc/{pid} && echo alive || echo dead")
        if out.strip() == "dead":
            log(f"  Finished at ~{i}min")
            break
        out2, _ = sh(f"grep -q 'Training completed' {run_log} 2>/dev/null && echo done || echo running")
        if out2.strip() == "done":
            log(f"  Finished at ~{i}min")
            break
        if i % 10 == 9:
            out3, _ = sh(f"grep 'best_eval_mean_shots' {run_log} 2>/dev/null | tail -1")
            m = re.findall(r"best_eval_mean_shots=([\d.]+)", out3)
            shots_now = min(float(x) for x in m) if m else None
            out4, _ = sh(f"grep time_elapsed {run_log} 2>/dev/null | tail -1")
            m2 = re.findall(r"time_elapsed\s*\|\s*(\d+)", out4)
            elapsed = int(m2[-1]) / 60 if m2 else 0
            log(f"  [{round(elapsed, 1)}min] best_eval_shots={shots_now}")
    else:
        log("  TIMEOUT — killing")
        kill_all_training()

    out, _ = sh(f"grep 'best_eval_mean_shots' {run_log} 2>/dev/null | tail -5")
    m = re.findall(r"best_eval_mean_shots=([\d.]+)", out)
    shots = min(float(x) for x in m) if m else None

    out2, _ = sh(f"grep time_elapsed {run_log} 2>/dev/null | tail -1")
    m2 = re.findall(r"time_elapsed\s*\|\s*(\d+)", out2)
    elapsed = int(m2[-1]) / 60 if m2 else 0

    desc = f"{tag} {preset} {sched} lr={lr} ent={ent} seed={seed} ts={total_ts}"

    if shots is None:
        record(tag, 0, elapsed, "crash", desc)
        return best, baseline

    if shots < best:
        log(f"  >>> NEW BEST: {shots} (was {best})")
        best = shots
        new_baseline = f"{model_dir}/best_model/best_model"
        out, _ = sh(f"test -e {new_baseline}.zip && echo exists || echo missing")
        if out.strip() == "exists":
            baseline = new_baseline
            log(f"  Baseline updated to: {baseline}")
        record(tag, shots, elapsed, "keep", desc)
    else:
        log(f"  No improvement: {shots} >= {best}")
        record(tag, shots, elapsed, "discard", desc)

    return best, baseline


def main():
    log("=" * 70)
    log("Autoresearch v18 — RL with sonar-constrained occupancy")
    log("=" * 70)

    if not os.path.exists(RESULTS_TSV):
        with open(RESULTS_TSV, "w") as f:
            f.write("shots\ttime_min\tstatus\tdesc\n")

    best = BEST_SHOTS_INIT
    baseline = BASELINE_INIT

    for exp in QUEUE:
        tag, preset, lr, ne, clip, ent, ent_final, sched, seed, total_ts = exp
        best, baseline = run_exp(
            tag, preset, lr, ne, clip, ent, ent_final, sched, seed,
            total_ts, baseline, best
        )

    log("")
    log("=" * 70)
    log(f"ALL DONE. Final best: {best}")
    log("=" * 70)


if __name__ == "__main__":
    main()
