"""
Autoresearch v14 — Escape the 114-shot local optimum.

v13 diagnosis:
- All 4 experiments stuck at 114.1 shots (baseline 114.08)
- Reward variants (miss=-0.45, info_gain variations) don't help
- Seed diversity doesn't help
- Conclusion: model is in a deep local optimum

v14 strategy — 3 orthogonal escape axes:
  Axis A: High entropy exploration (ent_coef=0.008 vs current 0.001)
           Force the policy to explore fundamentally different action patterns
  Axis B: Amplified reward signal (v14_precision: hit=4.0, win=25.0)
           Stronger gradient toward finishing games faster
  Axis C: Sonar-first reward (v14_sonar_first: sonar=+0.05, info_gain=0.5)
           Teach scan-before-fire strategy with positive sonar reward
  Axis D: High LR escape (lr=2e-5, 2x current)
           Jump out of local optimum by taking larger gradient steps

Queue (5 experiments, sequential, ~12M steps each):
  v14_01: v10_hit_strong  + ent_coef=0.008 (Axis A) — seed=42
  v14_02: v14_precision   + ent_coef=0.003 (Axis A+B) — seed=42
  v14_03: v14_sonar_first + ent_coef=0.005 (Axis A+C) — seed=42
  v14_04: v10_hit_strong  + lr=2e-5 + n_epochs=4 (Axis D) — seed=51
  v14_05: v14_win_dominant + ent_coef=0.005 — seed=42

All start from v11_03 baseline (114.08 shots).
Each run: 12M steps, n_steps=2048, batch_size=4096, n_epochs=6
Expected: ~5h per run → ~25h total
"""
import os, re, subprocess, time

AUTODL_ROOT = "/root/autodl-tmp"
REPO_ROOT   = "/root/autodl-tmp/BattleShip"
RL_DIR      = os.path.join(REPO_ROOT, "rl")
PYTHON      = "/root/miniconda3/bin/python3"
RESULTS_TSV = os.path.join(RL_DIR, "results_v14.tsv")

BEST_SHOTS_INIT = 114.08
BASELINE_INIT   = AUTODL_ROOT + "/autoresearch_v11_03/best_model/best_model"

# Format: (tag, preset, lr, n_epochs, clip, ent, ent_final, lr_sched, seed,
#          n_steps, total_ts, batch_size, gamma, n_envs)
QUEUE = [
    # Axis A: High entropy — force policy to explore new patterns
    ("v14_01", "v10_hit_strong",   "1e-5", 6, "0.05", "0.008", "0.001", "linear", 42, 2048, 12_000_000, 4096, "0.995", 64),
    # Axis A+B: Amplified signal + moderate entropy
    ("v14_02", "v14_precision",    "1e-5", 6, "0.05", "0.003", "0.001", "linear", 42, 2048, 12_000_000, 4096, "0.995", 64),
    # Axis A+C: Sonar-first + high entropy
    ("v14_03", "v14_sonar_first",  "1e-5", 6, "0.05", "0.005", "0.001", "linear", 42, 2048, 12_000_000, 4096, "0.995", 64),
    # Axis D: High LR escape (2x normal) with different seed
    ("v14_04", "v10_hit_strong",   "2e-5", 4, "0.05", "0.002", "0.001", "linear", 51, 2048, 12_000_000, 4096, "0.995", 64),
    # Win-dominant: 40x win bonus vs step cost — maximize game-end signal
    ("v14_05", "v14_win_dominant", "1e-5", 6, "0.05", "0.005", "0.001", "linear", 42, 2048, 12_000_000, 4096, "0.995", 64),
]


def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print("[" + ts + "] " + msg, flush=True)


def sh(cmd, timeout=60):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.stdout.strip(), r.stderr.strip()


def run_log_for(tag):
    return AUTODL_ROOT + "/run_" + tag + ".log"


def kill_all_training():
    sh("pkill -9 -f 'training.train' 2>/dev/null || true", timeout=15)
    sh("pkill -9 -f 'resource_tracker' 2>/dev/null || true", timeout=15)
    sh("pkill -9 -f 'forkserver' 2>/dev/null || true", timeout=15)
    time.sleep(8)
    out, _ = sh("ps aux | grep python | grep -v grep | grep -v tensorboard | grep -v jupyter | grep -v data_server | grep -v autoresearch_loop_v14 | wc -l")
    log("  Python procs after kill: " + out)


def launch(tag, preset, lr, ne, clip, ent, ent_final, sched, seed,
           n_steps, total_ts, batch_size, gamma, n_envs, baseline):
    run_log = run_log_for(tag)
    model_dir = AUTODL_ROOT + "/autoresearch_" + tag
    log_dir   = AUTODL_ROOT + "/autoresearch_logs/" + tag
    sh("mkdir -p " + model_dir + " " + log_dir)
    sh("true > " + run_log)

    launch_script = "/tmp/v14_launch_" + tag + ".sh"
    lines = [
        "#!/usr/bin/env bash",
        "set -e",
        "ulimit -n 65536",
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "export HF_ENDPOINT=https://hf-mirror.com",
        "export PYTHONUNBUFFERED=1",
        "cd " + RL_DIR,
        " ".join([
            PYTHON, "-m", "training.train",
            "--load_model",            baseline,
            "--total_timesteps",       str(total_ts),
            "--max_wall_time_seconds", "0",
            "--n_envs",                str(n_envs),
            "--n_steps",               str(n_steps),
            "--batch_size",            str(batch_size),
            "--n_epochs",              str(ne),
            "--gamma",                 gamma,
            "--clip_range",            clip,
            "--lr",                    lr,
            "--ent_coef",              ent,
            "--ent_coef_final",        ent_final,
            "--reward_preset",         preset,
            "--lr_schedule",           sched,
            "--eval_freq",             "50000",
            "--n_eval_episodes",       "50",
            "--use_reward_norm",
            "--no_fire_only",
            "--enemy_move_prob",       "0.02",
            "--enemy_move_max",        "3",
            "--seed",                  str(seed),
            "--use_subproc",
            "--progress_bar",
            "--model_dir",             model_dir,
            "--log_dir",               log_dir,
        ]) + " >> " + run_log + " 2>&1",
    ]
    with open(launch_script, "w") as f:
        f.write("\n".join(lines) + "\n")
    sh("chmod +x " + launch_script)
    sh("nohup bash " + launch_script + " > /dev/null 2>&1 &")
    time.sleep(20)
    out, _ = sh("pgrep -f 'training.train' | sort -n | head -1")
    return out.strip()


def is_done(pid, run_log):
    out, _ = sh("test -e /proc/" + str(pid) + " && echo alive || echo dead")
    if out.strip() == "dead":
        return True
    out2, _ = sh("grep -q 'Training completed' " + run_log + " 2>/dev/null && echo done || echo running")
    return out2.strip() == "done"


def extract_best_shots(run_log):
    """Parse best_eval_mean_shots from training summary (most accurate)."""
    out, _ = sh("grep 'best_eval_mean_shots' " + run_log + " 2>/dev/null | tail -5")
    m = re.findall(r"best_eval_mean_shots=([\d.]+)", out)
    if m:
        return min(float(x) for x in m)
    # Fallback: parse eval callback lines
    out2, _ = sh("grep 'Eval (50 eps):.*shots=' " + run_log + " 2>/dev/null")
    m2 = re.findall(r"shots=([\d.]+)", out2)
    return min(float(x) for x in m2) if m2 else None


def extract_elapsed_min(run_log):
    out, _ = sh("grep time_elapsed " + run_log + " 2>/dev/null | tail -1")
    m = re.findall(r"time_elapsed\s*\|\s*(\d+)", out)
    return int(m[-1]) / 60 if m else 0


def record(shots, time_min, status, desc):
    row = "\t".join([str(round(shots or 0, 2)), str(round(time_min, 1)), status, desc])
    with open(RESULTS_TSV, "a") as f:
        f.write(row + "\n")
    log("  Recorded: " + row)


def run_exp(tag, preset, lr, ne, clip, ent, ent_final, sched, seed,
            n_steps, total_ts, batch_size, gamma, n_envs, baseline, best):
    log("")
    log("=" * 70)
    log("Exp: " + tag + "  preset=" + preset + " lr=" + lr +
        " ent=" + ent + " seed=" + str(seed) + " gamma=" + gamma)
    log("  n_steps=" + str(n_steps) + " batch=" + str(batch_size) +
        " n_epochs=" + str(ne) + " n_envs=" + str(n_envs))
    log("  current_best=" + str(best) + "  baseline=" + baseline)

    kill_all_training()
    run_log = run_log_for(tag)
    pid = launch(tag, preset, lr, ne, clip, ent, ent_final, sched, seed,
                 n_steps, total_ts, batch_size, gamma, n_envs, baseline)
    log("  PID=" + str(pid))
    if not pid:
        log("  FAILED TO START -- check " + run_log)
        record(0, 0, "crash", tag + ": no pid")
        return best, baseline

    # ~700fps with new params, 12M steps ~17142s ~286min, add 30min buffer
    max_wait_min = int(total_ts / 700 / 60 * 1.3) + 30
    log("  Polling every 30s (max " + str(max_wait_min) + "min)...")
    for i in range(max_wait_min * 2 + 1):
        time.sleep(30)
        if is_done(pid, run_log):
            log("  Finished at ~" + str(i * 0.5) + "min")
            break
        if i % 10 == 9:
            shots_now = extract_best_shots(run_log)
            elapsed = extract_elapsed_min(run_log)
            log("  [" + str(round(elapsed, 1)) + "min] best_eval_shots=" + str(shots_now))
    else:
        log("  TIMEOUT -- killing")
        kill_all_training()

    shots = extract_best_shots(run_log)
    elapsed = extract_elapsed_min(run_log)
    desc = (tag + " " + preset + " " + sched + " lr=" + lr +
            " ent=" + ent + " seed=" + str(seed) + " n_steps=" + str(n_steps) +
            " ts=" + str(total_ts))

    if shots is None:
        record(0, elapsed, "crash", desc)
        return best, baseline

    if shots < best:
        log("  *** NEW BEST: " + str(shots) + " < " + str(best) + " ***")
        record(shots, elapsed, "keep", desc)
        new_baseline = AUTODL_ROOT + "/autoresearch_" + tag + "/best_model/best_model"
        return shots, new_baseline
    else:
        log("  DISCARD: " + str(shots) + " >= " + str(best))
        record(shots, elapsed, "discard", desc)
        return best, baseline


# ---- Main ----
log("=== Autoresearch v14 — Escape 114-shot local optimum ===")
log("Strategy: high entropy + amplified reward + sonar-first + high LR escape")
log("Baseline: " + BASELINE_INIT)
log("Best init: " + str(BEST_SHOTS_INIT) + " shots (v11_03)")

with open(RESULTS_TSV, "w") as f:
    f.write("shots\ttime_min\tstatus\tdesc\n")

BEST, BASELINE = BEST_SHOTS_INIT, BASELINE_INIT

for exp in QUEUE:
    tag, preset, lr, ne, clip, ent, ent_final, sched, seed, n_steps, total_ts, batch_size, gamma, n_envs = exp
    BEST, BASELINE = run_exp(
        tag, preset, lr, ne, clip, ent, ent_final, sched, seed,
        n_steps, total_ts, batch_size, gamma, n_envs, BASELINE, BEST
    )

log("")
log("=== v14 DONE. Final best: " + str(BEST) + " shots ===")
log("Best model: " + BASELINE)
out, _ = sh("cat " + RESULTS_TSV)
log("Full results:\n" + out)
