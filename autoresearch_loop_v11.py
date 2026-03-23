"""
Autoresearch v11 — sequential, 3h budgets, fixed PID tracking.

Root causes fixed vs v10:
1. PID BUG: pgrep 'training.train' | sort -rn | head -1 returned the HIGHEST PID,
   which is a forkserver subprocess that exits in ~30s. Loop thought experiment crashed.
   FIX: use sort -n | head -1 (LOWEST PID = the actual training.train parent process).
2. PARALLEL KILL: kill_all_training() at start of each batch killed running experiments.
   FIX: sequential execution — one experiment at a time, no batches.

Queue: re-run the important experiments from v10 that crashed/were killed.
Start from v9_01 checkpoint (117.0 shots) unless a v10 experiment produced better.
"""
import os, re, subprocess, time

AUTODL_ROOT = "/root/autodl-tmp"
REPO_ROOT   = "/root/autodl-tmp/BattleShip"
RL_DIR      = os.path.join(REPO_ROOT, "rl")
RESULTS_TSV = os.path.join(RL_DIR, "results_v11.tsv")

BEST_SHOTS_INIT = 117.0
BASELINE_INIT   = AUTODL_ROOT + "/autoresearch_v9_01/best_model/best_model"

# Sequential queue — most important experiments first
# (tag, preset, lr, ne, clip, ent, entf, sched, seed, n_steps, budget_sec)
QUEUE = [
    # ── Tier 1: The "does 3h help?" test — most critical ──
    # v10_01 was Killed after 1 iter; this is the top-priority re-run.
    ("v11_01", "efficiency_v2_infogain", "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, 512,  10800),

    # ── Tier 2: New reward shapes with 3h ──
    ("v11_02", "v10_step005",            "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, 512,  10800),
    ("v11_03", "v10_hit_strong",         "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, 512,  10800),
    ("v11_04", "v10_hunt",               "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, 512,  10800),
    ("v11_05", "v10_aggressive",         "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, 512,  10800),

    # ── Tier 3: Training process changes ──
    ("v11_06", "efficiency_v2_infogain", "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, 1024, 10800),
    ("v11_07", "efficiency_v2_infogain", "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 51, 512,  10800),
    ("v11_08", "efficiency_v2_infogain", "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 99, 512,  10800),
]


def log(msg):
    ts = time.strftime("%H:%M:%S")
    print("[" + ts + "] " + msg, flush=True)


def sh(cmd, timeout=30):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.stdout.strip(), r.stderr.strip()


def run_log_for(tag):
    return AUTODL_ROOT + "/run_" + tag + ".log"


def kill_all_training():
    sh("pkill -9 -f 'training.train' 2>/dev/null || true")
    sh("pkill -9 -f 'resource_tracker' 2>/dev/null || true")
    sh("pkill -9 -f 'forkserver' 2>/dev/null || true")
    sh("pkill -9 -f 'run_autoresearch.sh' 2>/dev/null || true")
    time.sleep(10)
    out, _ = sh("ps aux | grep python | grep -v grep | grep -v tensorboard | grep -v jupyter | grep -v data_server | wc -l")
    log("  Python procs after cleanup: " + out)


def is_training_done(training_pid, run_log):
    """Return True if training ended.

    FIX v11: training_pid is now the LOWEST PID from pgrep (the actual training
    process), not the HIGHEST (which was a short-lived forkserver subprocess).
    """
    if training_pid:
        out, _ = sh("test -e /proc/" + str(training_pid) + " && echo alive || echo dead")
        if out.strip() == "dead":
            log("  [is_done] PID " + str(training_pid) + " is gone")
            return True
    out2, _ = sh("grep -q 'Training completed' " + run_log + " 2>/dev/null && echo done || echo running")
    return out2.strip() == "done"


def get_best_shots(run_log):
    out, _ = sh("grep -E 'mean_shots' " + run_log + " 2>/dev/null | tail -20")
    out2, _ = sh("tail -100 " + run_log + " 2>/dev/null")
    combined = out + "\n" + out2
    m = re.findall(r'mean_shots[\s|]+([\d]+\.?[\d]*)', combined)
    if m:
        return min(float(x) for x in m)
    return None


def get_elapsed_sec(run_log):
    out, _ = sh("grep time_elapsed " + run_log + " | tail -1")
    m = re.findall(r'time_elapsed\s*\|\s*(\d+)', out)
    return int(m[-1]) if m else 0


def record(shots, time_min, status, desc):
    row = str(round(shots, 2)) + "\t" + str(round(time_min, 1)) + "\t" + status + "\t" + desc
    sh("echo '" + row + "' >> " + RESULTS_TSV)
    log("  Recorded: " + row)


def launch(tag, preset, lr, ne, clip, ent, entf, sched, seed, n_steps, budget, baseline):
    run_log = run_log_for(tag)
    sh("true > " + run_log)
    log("  run.log cleared: " + run_log)

    env = (
        "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
        " EXPERIMENT_TAG=" + tag +
        " LR=" + lr +
        " N_EPOCHS=" + str(ne) +
        " CLIP_RANGE=" + clip +
        " ENT_COEF=" + ent +
        " ENT_COEF_FINAL=" + entf +
        " REWARD_PRESET=" + preset +
        " LR_SCHEDULE=" + sched +
        " TIME_BUDGET=" + str(budget) +
        " SEED=" + str(seed) +
        " N_STEPS=" + str(n_steps) +
        " BASELINE_MODEL=" + baseline
    )
    cmd = (
        "nohup bash -c 'ulimit -n 65536; cd " + RL_DIR +
        " && " + env + " bash run_autoresearch.sh' > " + run_log + " 2>&1 &"
    )
    sh(cmd, timeout=15)
    time.sleep(25)

    # FIX: use sort -n | head -1 to get LOWEST PID = the actual training process.
    # sort -rn | head -1 (highest) was a forkserver subprocess — dies in ~30s.
    out, _ = sh("pgrep -f 'training.train' | sort -n | head -1")
    return out.strip()


def wait_done(tag, training_pid, run_log, timeout_min=195):
    log("  Waiting " + tag + " pid=" + str(training_pid) + " (max " + str(timeout_min) + "min)...")
    for i in range(timeout_min * 2):
        time.sleep(30)
        if is_training_done(training_pid, run_log):
            log("  Done ~" + str((i + 1) * 0.5) + "min")
            return True
        if i % 20 == 19:  # every 10 min
            log("  [" + str((i + 1) * 0.5) + "min] best=" + str(get_best_shots(run_log)))
    log("  TIMEOUT -- killing")
    kill_all_training()
    return False


def run_exp(tag, preset, lr, ne, clip, ent, entf, sched, seed, n_steps, budget, baseline, best):
    log("\n" + "=" * 60)
    log("Exp: " + tag + "  preset=" + preset + " lr=" + lr +
        " ne=" + str(ne) + " n_steps=" + str(n_steps) + " seed=" + str(seed))
    log("  budget=" + str(budget) + "s  current_best=" + str(best))

    kill_all_training()

    run_log = run_log_for(tag)
    pid = launch(tag, preset, lr, ne, clip, ent, entf, sched, seed, n_steps, budget, baseline)
    log("  PID=" + str(pid))
    if not pid:
        log("  FAILED TO START — check " + run_log)
        record(0.0, 0.0, "crash", tag + ": no pid")
        return best, baseline

    timeout_min = budget // 60 + 15
    timed_out = not wait_done(tag, pid, run_log, timeout_min)
    shots = get_best_shots(run_log)
    elapsed = get_elapsed_sec(run_log) / 60
    desc = (tag + " " + preset + " lr=" + lr + " ne=" + str(ne) +
            " ns=" + str(n_steps) + " seed=" + str(seed))
    log("  shots=" + str(shots) + " elapsed=" + str(round(elapsed, 1)) +
        "min timeout=" + str(timed_out))

    if shots is None or timed_out:
        record(0.0, elapsed, "crash", desc)
        return best, baseline
    if shots < best:
        log("  NEW BEST: " + str(shots) + " < " + str(best))
        record(shots, elapsed, "keep", desc)
        return shots, AUTODL_ROOT + "/autoresearch_" + tag + "/best_model/best_model"
    else:
        log("  DISCARD: " + str(shots) + " >= " + str(best))
        record(shots, elapsed, "discard", desc)
        return best, baseline


log("=== Autoresearch v11 — sequential, 3h budgets, fixed PID tracking ===")
log("Fix: pgrep | sort -n | head -1 (lowest PID = actual training process)")
log("Baseline: " + str(BEST_SHOTS_INIT) + " shots (v9_01)")

line, _ = sh("grep 'export HF_TOKEN=' ~/.bashrc | sed \"s/.*HF_TOKEN=//;s/[\\\"']//g\" | head -1")
if line:
    os.environ["HF_TOKEN"] = line
    os.environ["HUGGING_FACE_HUB_TOKEN"] = line

sh("echo 'shots\ttime_min\tstatus\tdesc' > " + RESULTS_TSV)

BEST, BASELINE = BEST_SHOTS_INIT, BASELINE_INIT

for exp in QUEUE:
    tag, preset, lr, ne, clip, ent, entf, sched, seed, n_steps, budget = exp
    BEST, BASELINE = run_exp(
        tag, preset, lr, ne, clip, ent, entf, sched, seed, n_steps, budget, BASELINE, BEST
    )

log("\n=== Done. Final best: " + str(BEST) + " | " + BASELINE + " ===")
out, _ = sh("cat " + RESULTS_TSV)
log("results:\n" + out)
