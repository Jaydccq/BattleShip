"""
Autoresearch v17 — BC pre-train (sonar-smart expert) → RL fine-tune.

Strategy:
  1. BC pre-train with sonar-constrained occupancy expert (~109 shots)
     - 20 rounds × 50k steps = 1M expert steps
     - fire_only=False (teaches sonar usage)
     - Expert uses sonar in first 3 actions + constrained occupancy
  2. RL fine-tune the BC model with v16_sonar_fix reward preset
     - Sonar overlap penalty discourages duplicate scans
     - Moderate adjacency (0.8) for hunt follow-through
     - 25M steps, cosine LR schedule
  3. If improvement found, additional RL fine-tune with lower LR

Queue:
  v17_bc:   BC pre-train (1M expert steps, fire_only=False)
  v17_rl01: RL fine-tune with v16_sonar_fix, 25M steps, cosine, lr=1e-5
  v17_rl02: RL fine-tune with v16_hunt_focus, 25M steps, cosine, lr=1e-5
  v17_rl03: RL fine-tune with v16_win_push, 25M steps, cosine, lr=1e-5
  v17_rl04: Best of 01-03 → continue 15M with lr=5e-6
  v17_rl05: Best of 01-03 → continue 15M with ent=0.005, seed=99
"""
import os
import re
import subprocess
import time

AUTODL_ROOT = "/root/autodl-tmp"
REPO_ROOT = "/root/autodl-tmp/BattleShip"
RL_DIR = os.path.join(REPO_ROOT, "rl")
PYTHON = "/root/miniconda3/bin/python3"
RESULTS_TSV = os.path.join(RL_DIR, "results_v17.tsv")

BEST_SHOTS_INIT = 114.08  # current best (v11_03)


def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def sh(cmd, timeout=120):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.stdout.strip(), r.stderr.strip()


def kill_all_training():
    sh("pkill -9 -f 'training.train' 2>/dev/null || true", timeout=15)
    sh("pkill -9 -f 'bc_pretrain' 2>/dev/null || true", timeout=15)
    sh("pkill -9 -f 'resource_tracker' 2>/dev/null || true", timeout=15)
    sh("pkill -9 -f 'forkserver' 2>/dev/null || true", timeout=15)
    time.sleep(5)


def record(tag, shots, time_min, status, desc):
    row = "\t".join([str(round(shots or 0, 2)), str(round(time_min, 1)), status, desc])
    with open(RESULTS_TSV, "a") as f:
        f.write(row + "\n")
    log(f"  Recorded: {row}")


# ─── Phase 1: BC Pre-training ───────────────────────────────────

def run_bc_pretrain():
    """Run BC pre-training with sonar-smart expert. Returns path to BC model."""
    log("=" * 70)
    log("Phase 1: BC Pre-training with sonar-smart expert")
    log("=" * 70)

    bc_model_dir = f"{AUTODL_ROOT}/autoresearch_v17_bc"
    bc_log = f"{AUTODL_ROOT}/run_v17_bc.log"
    sh(f"mkdir -p {bc_model_dir}")
    sh(f"true > {bc_log}")

    # Write the BC launch script
    launch_script = "/tmp/v17_bc_launch.sh"
    bc_cmd = " ".join([
        PYTHON, "-m", "training.bc_pretrain",
        "--n_rounds", "20",
        "--steps_per_round", "50000",
        "--epsilon", "0.10",
        "--n_epochs", "5",
        "--batch_size", "1024",
        "--lr", "1e-4",
        "--features_dim", "256",
        "--no_fire_only",        # allow sonar actions
        "--model_dir", bc_model_dir,
        "--seed", "42",
        "--device", "auto",
    ])
    lines = [
        "#!/usr/bin/env bash",
        "set -e",
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "export HF_ENDPOINT=https://hf-mirror.com",
        "export PYTHONUNBUFFERED=1",
        f"cd {RL_DIR}",
        f"{bc_cmd} >> {bc_log} 2>&1",
    ]
    with open(launch_script, "w") as f:
        f.write("\n".join(lines) + "\n")
    sh(f"chmod +x {launch_script}")
    sh(f"nohup bash {launch_script} > /dev/null 2>&1 &")
    time.sleep(10)

    out, _ = sh("pgrep -f 'bc_pretrain' | sort -n | head -1")
    pid = out.strip()
    log(f"  BC PID={pid}")
    if not pid:
        log("  BC FAILED TO START")
        return None

    # Poll until done (BC is fast, ~30-60 min)
    for i in range(120):  # max 120 min
        time.sleep(60)
        out, _ = sh(f"test -e /proc/{pid} && echo alive || echo dead")
        if out.strip() == "dead":
            log(f"  BC finished at ~{i+1}min")
            break
        if i % 5 == 4:
            out2, _ = sh(f"grep 'Round' {bc_log} | tail -1")
            log(f"  [{i+1}min] {out2}")
    else:
        log("  BC TIMEOUT — killing")
        sh(f"kill -9 {pid} 2>/dev/null || true")
        return None

    # Check result
    bc_model_path = f"{bc_model_dir}/bc_pretrained"
    out, _ = sh(f"test -e {bc_model_path}.zip && echo exists || echo missing")
    if out.strip() != "exists":
        log(f"  BC model not found at {bc_model_path}")
        return None

    # Check BC eval from log
    out, _ = sh(f"grep 'BC policy eval' {bc_log} | tail -1")
    log(f"  BC result: {out}")
    record("v17_bc", 0, 0, "bc_done", f"BC pretrain: {out}")

    return bc_model_path


# ─── Phase 2: RL Fine-tuning ────────────────────────────────────

RL_QUEUE = [
    # (tag, preset, lr, n_epochs, clip, ent, ent_final, sched, seed, total_ts)
    ("v17_rl01", "v16_sonar_fix",  "1e-5", 6, "0.05", "0.002", "0.001", "cosine", 42, 25_000_000),
    ("v17_rl02", "v16_hunt_focus", "1e-5", 6, "0.05", "0.002", "0.001", "cosine", 42, 25_000_000),
    ("v17_rl03", "v16_win_push",   "1e-5", 6, "0.05", "0.002", "0.001", "cosine", 42, 25_000_000),
    # Fine-tune best (baseline updated dynamically)
    ("v17_rl04", "v16_sonar_fix",  "5e-6", 8, "0.03", "0.001", "0.0005","cosine", 51, 15_000_000),
    ("v17_rl05", "v16_sonar_fix",  "8e-6", 6, "0.05", "0.005", "0.001", "cosine", 99, 15_000_000),
]


def run_rl_exp(tag, preset, lr, ne, clip, ent, ent_final, sched, seed,
               total_ts, baseline, best):
    log("")
    log("=" * 70)
    log(f"RL Exp: {tag}  preset={preset} lr={lr} ent={ent} seed={seed}")
    log(f"  total_ts={total_ts}  baseline={baseline}  current_best={best}")

    kill_all_training()

    run_log = f"{AUTODL_ROOT}/run_{tag}.log"
    model_dir = f"{AUTODL_ROOT}/autoresearch_{tag}"
    log_dir = f"{AUTODL_ROOT}/autoresearch_logs/{tag}"
    sh(f"mkdir -p {model_dir} {log_dir}")
    sh(f"true > {run_log}")

    launch_script = f"/tmp/v17_launch_{tag}.sh"
    cmd_parts = [
        PYTHON, "-m", "training.train",
        "--load_model", baseline,
        "--total_timesteps", str(total_ts),
        "--max_wall_time_seconds", "0",
        "--n_envs", "64",
        "--n_steps", "2048",
        "--batch_size", "4096",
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

    # Extract results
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
    log("Autoresearch v17 — BC (sonar expert) → RL fine-tune")
    log("=" * 70)

    if not os.path.exists(RESULTS_TSV):
        with open(RESULTS_TSV, "w") as f:
            f.write("shots\ttime_min\tstatus\tdesc\n")

    # Phase 1: BC Pre-training
    bc_model_path = run_bc_pretrain()
    if bc_model_path is None:
        log("BC FAILED — aborting")
        return

    # Phase 2: RL Fine-tuning from BC model
    best = BEST_SHOTS_INIT
    baseline = bc_model_path

    for exp in RL_QUEUE:
        tag, preset, lr, ne, clip, ent, ent_final, sched, seed, total_ts = exp
        best, baseline = run_rl_exp(
            tag, preset, lr, ne, clip, ent, ent_final, sched, seed,
            total_ts, baseline, best
        )

    log("")
    log("=" * 70)
    log(f"ALL DONE. Final best: {best}")
    log("=" * 70)


if __name__ == "__main__":
    main()
