"""
Autoresearch v13 — correct baseline + magic seed on AutoDL.

Lessons from v11/v12:
- best_model.zip (phase5b) = 121.4 shots WITH enemy movement
- 106.9 claim was WITHOUT enemy movement (different eval context)
- v11_03 (v10_hit_strong, seed=42) is the ACTUAL best: 114.08 shots (50-ep eval)
- v12 used wrong BEST_SHOTS_INIT (106.9 instead of ~114)
- seed=51 ("magic seed" from local machine) was NEVER tested on AutoDL!
- v11_07 (seed=51) was queued but never ran because v11 stopped at v11_06

v13 strategy:
- Start from v11_03 checkpoint (114.08 shots) — actual AutoDL best
- Test seed=51 first: it gave 106.9 (no-enemy) locally, may excel with enemies too
- Run 10M steps per experiment for thorough exploration
- Record actual best_eval_mean_shots (not regex heuristic)
"""
import os, re, subprocess, time

AUTODL_ROOT = "/root/autodl-tmp"
REPO_ROOT   = "/root/autodl-tmp/BattleShip"
RL_DIR      = os.path.join(REPO_ROOT, "rl")
PYTHON      = "/root/miniconda3/bin/python3"
RESULTS_TSV = os.path.join(RL_DIR, "results_v13.tsv")

# Actual best: v11_03 scored 114.08 shots in 50-ep eval
BEST_SHOTS_INIT = 114.08
BASELINE_INIT   = AUTODL_ROOT + "/autoresearch_v11_03/best_model/best_model"

# Queue: (tag, preset, lr, n_epochs, clip, ent, entf, lr_sched, seed, n_steps, total_ts)
QUEUE = [
    # PRIMARY: seed=51 (magic seed) + efficiency_v2_infogain — NEVER tested on AutoDL
    # v11_07 was this exact experiment but was never reached. This is the top priority.
    ("v13_01", "efficiency_v2_infogain", "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 51, 512, 10_000_000),
    # v10_hit_strong + seed=51: the preset that achieved 114.08, now with magic seed
    ("v13_02", "v10_hit_strong",         "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 51, 512, 10_000_000),
    # efficiency_v2_infogain + seed=99: unexplored seed
    ("v13_03", "efficiency_v2_infogain", "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 99, 512, 10_000_000),
    # efficiency_v2_infogain + seed=42 + 10M: plain continuation from v11_03
    ("v13_04", "efficiency_v2_infogain", "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, 512, 10_000_000),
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
    out, _ = sh("ps aux | grep python | grep -v grep | grep -v tensorboard | grep -v jupyter | grep -v data_server | grep -v autoresearch_loop_v13 | wc -l")
    log("  Python procs after kill: " + out)


def launch(tag, preset, lr, ne, clip, ent, entf, sched, seed, n_steps, total_ts, baseline):
    run_log = run_log_for(tag)
    model_dir = AUTODL_ROOT + "/autoresearch_" + tag
    log_dir   = AUTODL_ROOT + "/autoresearch_logs/" + tag
    sh("mkdir -p " + model_dir + " " + log_dir)
    sh("true > " + run_log)

    launch_script = "/tmp/v13_launch_" + tag + ".sh"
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
            "--load_model",       baseline,
            "--total_timesteps",  str(total_ts),
            "--max_wall_time_seconds", "0",
            "--n_envs",           "64",
            "--n_steps",          str(n_steps),
            "--batch_size",       "1024",
            "--n_epochs",         str(ne),
            "--gamma",            "0.995",
            "--clip_range",       clip,
            "--lr",               lr,
            "--ent_coef",         ent,
            "--ent_coef_final",   entf,
            "--reward_preset",    preset,
            "--lr_schedule",      sched,
            "--eval_freq",        "50000",   # eval every 50K for better resolution
            "--n_eval_episodes",  "50",
            "--use_reward_norm",
            "--no_fire_only",
            "--enemy_move_prob",  "0.02",
            "--enemy_move_max",   "3",
            "--seed",             str(seed),
            "--use_subproc",
            "--progress_bar",
            "--model_dir",        model_dir,
            "--log_dir",          log_dir,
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


def run_exp(tag, preset, lr, ne, clip, ent, entf, sched, seed, n_steps, total_ts, baseline, best):
    log("")
    log("=" * 65)
    log("Exp: " + tag + "  preset=" + preset + " lr_sched=" + sched +
        " seed=" + str(seed) + " total_ts=" + str(total_ts))
    log("  current_best=" + str(best) + "  baseline=" + baseline)

    kill_all_training()
    run_log = run_log_for(tag)
    pid = launch(tag, preset, lr, ne, clip, ent, entf, sched, seed, n_steps, total_ts, baseline)
    log("  PID=" + str(pid))
    if not pid:
        log("  FAILED TO START -- check " + run_log)
        record(0, 0, "crash", tag + ": no pid")
        return best, baseline

    # fps ~950, 10M steps ~ 10500s ~ 175min, add 30min buffer
    max_wait_min = int(total_ts / 950 / 60 * 1.3) + 30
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
    desc = tag + " " + preset + " " + sched + " seed=" + str(seed) + " ts=" + str(total_ts)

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
log("=== Autoresearch v13 — correct baseline v11_03 (114.08) + magic seed=51 ===")
log("Baseline: " + BASELINE_INIT)
log("Best init: " + str(BEST_SHOTS_INIT) + " shots (v11_03, 50-ep eval, enemy_move_prob=0.02)")

with open(RESULTS_TSV, "w") as f:
    f.write("shots\ttime_min\tstatus\tdesc\n")

BEST, BASELINE = BEST_SHOTS_INIT, BASELINE_INIT

for exp in QUEUE:
    tag, preset, lr, ne, clip, ent, entf, sched, seed, n_steps, total_ts = exp
    BEST, BASELINE = run_exp(
        tag, preset, lr, ne, clip, ent, entf, sched, seed, n_steps, total_ts, BASELINE, BEST
    )

log("")
log("=== v13 DONE. Final best: " + str(BEST) + " shots ===")
log("Best model: " + BASELINE)
out, _ = sh("cat " + RESULTS_TSV)
log("Full results:\n" + out)
