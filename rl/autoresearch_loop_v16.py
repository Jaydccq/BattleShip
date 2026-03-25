"""
Autoresearch v16 -- Corrected strategy from battle-log analysis.

V15 POSTMORTEM:
  V15 assumed model never uses sonar. WRONG. Training logs show avg_sonars_used=3.
  Battle log game 2 confirms: enemy used sonar at H4, M4 (3 times).
  V15 removed all sonar rewards -> destroyed working sonar learning signal.
  V15 set adjacency=4.0 -> rewarded missing near hits MORE than hitting. Nonsense.

CORRECT ROOT CAUSE (from 2 games, 206+244 turns):
  1. Sonar waste: model scans same area multiple times (M4 scanned 3x in game 2!)
     -> Added reward_sonar_overlap to env.py: penalizes scanning already-known areas
  2. Hunt inconsistency: after hit, sometimes wanders before following up
     -> Moderate adjacency (0.5-1.5, not 4.0) to encourage follow-through
  3. 114-shot plateau: v11_03 hit_strong at 114.08 hasn't improved in v13/v14
     -> Longer training (25M steps), sonar overlap fix, combined improvements

KEY ENV CHANGE: reward_sonar_overlap added to env.py _execute_sonar.
  overlap_frac = (already_known cells) / (total diamond cells)
  reward += overlap_frac * reward_sonar_overlap (negative = penalty for re-scanning)

Queue:
  v16_01: v16_sonar_fix (core fix) + 25M steps + seed=42
  v16_02: v16_control (overlap-only, no adjacency) + 25M steps + seed=42
  v16_03: v16_hunt_focus (stronger adjacency + overlap) + 25M steps + seed=42
  v16_04: v16_sonar_strict (harsh overlap) + 25M steps + seed=42
  v16_05: v16_win_push (massive win bonus) + 25M steps + seed=42
  v16_06: Best of 01-05 -> continue 15M with lr=5e-6 + seed=51
  v16_07: Best of 01-05 -> continue 15M with ent=0.005 + seed=99
"""
import os
import re
import subprocess
import time

AUTODL_ROOT = "/root/autodl-tmp"
REPO_ROOT = "/root/autodl-tmp/BattleShip"
RL_DIR = os.path.join(REPO_ROOT, "rl")
PYTHON = "/root/miniconda3/bin/python3"
RESULTS_TSV = os.path.join(RL_DIR, "results_v16.tsv")

BEST_SHOTS_INIT = 114.08
BASELINE_INIT = AUTODL_ROOT + "/autoresearch_v11_03/best_model/best_model"

# Format: (tag, preset, lr, n_epochs, clip, ent, ent_final, lr_sched, seed,
#          n_steps, total_ts, batch_size, gamma, n_envs)
QUEUE = [
    # PRIMARY FIX: sonar overlap penalty + moderate adjacency
    ("v16_01", "v16_sonar_fix", "1e-5", 6, "0.05", "0.002", "0.001", "cosine", 42, 2048, 25_000_000, 4096, "0.995", 64),
    # CONTROL: overlap penalty only (no adjacency) - isolate overlap effect
    ("v16_02", "v16_control", "1e-5", 6, "0.05", "0.002", "0.001", "cosine", 42, 2048, 25_000_000, 4096, "0.995", 64),
    # HUNT FOCUS: stronger adjacency + overlap fix
    ("v16_03", "v16_hunt_focus", "1e-5", 6, "0.05", "0.002", "0.001", "cosine", 42, 2048, 25_000_000, 4096, "0.995", 64),
    # STRICT SONAR: harsh overlap penalty + stronger info gain
    ("v16_04", "v16_sonar_strict", "1e-5", 6, "0.05", "0.002", "0.001", "cosine", 42, 2048, 25_000_000, 4096, "0.995", 64),
    # WIN PUSH: massive terminal reward
    ("v16_05", "v16_win_push", "1e-5", 6, "0.05", "0.002", "0.001", "cosine", 42, 2048, 25_000_000, 4096, "0.995", 64),
    # FINE-TUNE best: lower LR + different seed (baseline updated dynamically)
    ("v16_06", "v16_sonar_fix", "5e-6", 8, "0.03", "0.001", "0.0005", "cosine", 51, 2048, 15_000_000, 4096, "0.995", 64),
    # FINE-TUNE best: more entropy + different seed
    ("v16_07", "v16_sonar_fix", "8e-6", 6, "0.05", "0.005", "0.001", "cosine", 99, 2048, 15_000_000, 4096, "0.995", 64),
]


def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def sh(cmd, timeout=60):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.stdout.strip(), r.stderr.strip()


def run_log_for(tag):
    return f"{AUTODL_ROOT}/run_{tag}.log"


def kill_all_training():
    sh("pkill -9 -f 'training.train' 2>/dev/null || true", timeout=15)
    sh("pkill -9 -f 'resource_tracker' 2>/dev/null || true", timeout=15)
    sh("pkill -9 -f 'forkserver' 2>/dev/null || true", timeout=15)
    time.sleep(8)
    out, _ = sh(
        "ps aux | grep python | grep -v grep | grep -v tensorboard "
        "| grep -v jupyter | grep -v data_server "
        "| grep -v autoresearch_loop_v16 | wc -l"
    )
    log(f"  Python procs after kill: {out}")


def launch(tag, preset, lr, ne, clip, ent, ent_final, sched, seed,
           n_steps, total_ts, batch_size, gamma, n_envs, baseline):
    run_log = run_log_for(tag)
    model_dir = f"{AUTODL_ROOT}/autoresearch_{tag}"
    log_dir = f"{AUTODL_ROOT}/autoresearch_logs/{tag}"
    sh(f"mkdir -p {model_dir} {log_dir}")
    sh(f"true > {run_log}")

    launch_script = f"/tmp/v16_launch_{tag}.sh"
    cmd_parts = [
        PYTHON, "-m", "training.train",
        "--load_model", baseline,
        "--total_timesteps", str(total_ts),
        "--max_wall_time_seconds", "0",
        "--n_envs", str(n_envs),
        "--n_steps", str(n_steps),
        "--batch_size", str(batch_size),
        "--n_epochs", str(ne),
        "--gamma", gamma,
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
    script_lines = [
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
        f.write("\n".join(script_lines) + "\n")
    sh(f"chmod +x {launch_script}")
    sh(f"nohup bash {launch_script} > /dev/null 2>&1 &")
    time.sleep(20)
    out, _ = sh("pgrep -f 'training.train' | sort -n | head -1")
    return out.strip()


def is_done(pid, run_log):
    out, _ = sh(f"test -e /proc/{pid} && echo alive || echo dead")
    if out.strip() == "dead":
        return True
    out2, _ = sh(f"grep -q 'Training completed' {run_log} 2>/dev/null && echo done || echo running")
    return out2.strip() == "done"


def extract_best_shots(run_log):
    out, _ = sh(f"grep 'best_eval_mean_shots' {run_log} 2>/dev/null | tail -5")
    m = re.findall(r"best_eval_mean_shots=([\d.]+)", out)
    if m:
        return min(float(x) for x in m)
    out2, _ = sh(f"grep 'Eval (50 eps):.*shots=' {run_log} 2>/dev/null")
    m2 = re.findall(r"shots=([\d.]+)", out2)
    return min(float(x) for x in m2) if m2 else None


def extract_elapsed_min(run_log):
    out, _ = sh(f"grep time_elapsed {run_log} 2>/dev/null | tail -1")
    m = re.findall(r"time_elapsed\s*\|\s*(\d+)", out)
    return int(m[-1]) / 60 if m else 0


def record(tag, shots, time_min, status, desc):
    row = "\t".join([str(round(shots or 0, 2)), str(round(time_min, 1)), status, desc])
    with open(RESULTS_TSV, "a") as f:
        f.write(row + "\n")
    log(f"  Recorded: {row}")


def run_exp(tag, preset, lr, ne, clip, ent, ent_final, sched, seed,
            n_steps, total_ts, batch_size, gamma, n_envs, baseline, best):
    log("")
    log("=" * 70)
    log(f"Exp: {tag}  preset={preset} lr={lr} ent={ent} seed={seed} sched={sched}")
    log(f"  n_steps={n_steps} batch={batch_size} n_epochs={ne} n_envs={n_envs} total_ts={total_ts}")
    log(f"  current_best={best}  baseline={baseline}")

    kill_all_training()
    run_log = run_log_for(tag)
    pid = launch(tag, preset, lr, ne, clip, ent, ent_final, sched, seed,
                 n_steps, total_ts, batch_size, gamma, n_envs, baseline)
    log(f"  PID={pid}")
    if not pid:
        log(f"  FAILED TO START -- check {run_log}")
        record(tag, 0, 0, "crash", f"{tag}: no pid")
        return best, baseline

    max_wait_min = int(total_ts / 600 / 60 * 1.3) + 30
    log(f"  Polling every 60s (max {max_wait_min}min)...")
    for i in range(max_wait_min + 1):
        time.sleep(60)
        if is_done(pid, run_log):
            log(f"  Finished at ~{i}min")
            break
        if i % 10 == 9:
            shots_now = extract_best_shots(run_log)
            elapsed = extract_elapsed_min(run_log)
            log(f"  [{round(elapsed, 1)}min] best_eval_shots={shots_now}")
    else:
        log("  TIMEOUT -- killing")
        kill_all_training()

    shots = extract_best_shots(run_log)
    elapsed = extract_elapsed_min(run_log)
    desc = (
        f"{tag} {preset} {sched} lr={lr} ent={ent} seed={seed} "
        f"n_steps={n_steps} ts={total_ts}"
    )

    if shots is None:
        record(tag, 0, elapsed, "crash", desc)
        return best, baseline

    if shots < best:
        log(f"  >>> NEW BEST: {shots} (was {best})")
        best = shots
        model_dir = f"{AUTODL_ROOT}/autoresearch_{tag}"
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
    log("Autoresearch v16 -- Corrected strategy (sonar fix + overlap penalty)")
    log("=" * 70)

    if not os.path.exists(RESULTS_TSV):
        with open(RESULTS_TSV, "w") as f:
            f.write("shots\ttime_min\tstatus\tdesc\n")

    best = BEST_SHOTS_INIT
    baseline = BASELINE_INIT

    for exp in QUEUE:
        (tag, preset, lr, ne, clip, ent, ent_final,
         sched, seed, n_steps, total_ts, batch_size, gamma, n_envs) = exp
        best, baseline = run_exp(
            tag, preset, lr, ne, clip, ent, ent_final, sched, seed,
            n_steps, total_ts, batch_size, gamma, n_envs, baseline, best
        )

    log("")
    log("=" * 70)
    log(f"ALL EXPERIMENTS DONE. Final best: {best}")
    log("=" * 70)


if __name__ == "__main__":
    main()
