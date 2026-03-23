"""
Autoresearch v8 — fixes pgrep null-byte bug from v7.

Root cause of v7 all-crashes: pgrep -f 'python.*-m training' fails because
/proc/PID/cmdline stores args as null-byte-separated strings. The space
in '-m training' doesn't match the \\x00 between those args.
pgrep -f 'training.train' works (single token, no null bytes to cross).

Additionally: use PID-based liveness check so crashed training is detected
within one 30-second poll (not only after 55-min timeout).

Fixes:
  1. launch(): clear run.log before starting (prevents 'Training completed'
     false-positive from previous experiment).
  2. launch(): use pgrep -f 'training.train' to get training PID.
  3. is_training_done(): check /proc/<pid> existence for fast crash detection.
  4. is_training_done(): also check 'Training completed' in run.log for
     graceful completion.

Queue: same 20 experiments as v7 (none completed validly due to v7 bug).
"""
import os, re, subprocess, time

AUTODL_ROOT = "/root/autodl-tmp"
REPO_ROOT   = "/root/autodl-tmp/BattleShip"
RL_DIR      = os.path.join(REPO_ROOT, "rl")
RESULTS_TSV = os.path.join(RL_DIR, "results_v8.tsv")
RUN_LOG     = os.path.join(AUTODL_ROOT, "run.log")

BEST_SHOTS_INIT = 118.26
BASELINE_INIT   = AUTODL_ROOT + "/battleship_models_phase6a/best_model/best_model"

# (tag, preset, lr, n_epochs, clip, ent_coef, ent_coef_final, sched, seed, _)
QUEUE = [
    # --- Core: efficiency_v2_infogain family (never fairly measured) ---
    ("v8_01", "efficiency_v2_infogain",          "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v8_02", "efficiency_v2_infogain_025",      "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v8_03", "efficiency_v2_infogain_miss040",  "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v8_04", "efficiency_v2_infogain_sonar020", "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    # --- LR variants ---
    ("v8_05", "efficiency_v2_infogain",          "5e-6", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v8_06", "efficiency_v2_infogain",          "8e-6", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v8_07", "efficiency_v2_infogain",          "2e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    # --- Epoch variants ---
    ("v8_08", "efficiency_v2_infogain",          "1e-5", 3, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v8_09", "efficiency_v2_infogain",          "1e-5", 1, "0.05", "0.001",  "0.0002", "linear", 42, None),
    # --- Clip range variants ---
    ("v8_10", "efficiency_v2_infogain",          "1e-5", 2, "0.03", "0.001",  "0.0002", "linear", 42, None),
    ("v8_11", "efficiency_v2_infogain",          "1e-5", 2, "0.08", "0.001",  "0.0002", "linear", 42, None),
    # --- New untested reward presets ---
    ("v8_12", "efficiency_v2_infogain_step0025", "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v8_13", "ar_sonar030",                     "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v8_14", "ar_miss050_infogain030",          "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v8_15", "ar_win15",                        "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    # --- Entropy tuning ---
    ("v8_16", "efficiency_v2_infogain",          "1e-5", 2, "0.05", "0.0005", "0.0001", "linear", 42, None),
    # --- Second seeds ---
    ("v8_17", "efficiency_v2_infogain",          "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 51, None),
    ("v8_18", "efficiency_v2_infogain",          "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 99, None),
    # --- Tier 3 combinations ---
    ("v8_19", "efficiency_v2_infogain",          "8e-6", 3, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v8_20", "efficiency_v2_infogain_miss040",  "5e-6", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
]


def log(msg):
    ts = time.strftime("%H:%M:%S")
    print("[" + ts + "] " + msg, flush=True)


def sh(cmd, timeout=30):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.stdout.strip(), r.stderr.strip()


def kill_all_training():
    sh("pkill -9 -f 'training.train' 2>/dev/null || true")
    sh("pkill -9 -f 'resource_tracker' 2>/dev/null || true")
    sh("pkill -9 -f 'forkserver' 2>/dev/null || true")
    sh("pkill -9 -f 'run_autoresearch.sh' 2>/dev/null || true")
    time.sleep(10)
    out, _ = sh("ps aux | grep python | grep -v grep | grep -v tensorboard | grep -v jupyter | grep -v data_server | wc -l")
    log("  Python procs after cleanup: " + out)


def is_training_done(training_pid=None):
    """Return True if training ended (crash or graceful completion).

    Uses /proc/<pid> existence for fast crash detection, plus 'Training
    completed' string in run.log for graceful completion confirmation.
    """
    if training_pid:
        out, _ = sh("test -e /proc/" + str(training_pid) + " && echo alive || echo dead")
        if out.strip() == "dead":
            log("  [is_done] PID " + str(training_pid) + " is gone")
            return True
    out2, _ = sh("grep -c 'Training completed' " + RUN_LOG + " 2>/dev/null || echo 0")
    return out2.strip() not in ("0", "")


def get_log_tail(n=100):
    out, _ = sh("tail -" + str(n) + " " + RUN_LOG + " 2>/dev/null")
    return out


def get_best_shots():
    out, _ = sh("grep -E 'mean_shots' " + RUN_LOG + " 2>/dev/null | tail -20")
    tail = get_log_tail(100)
    combined = out + "\n" + tail
    m = re.findall(r'mean_shots[\s|]+([\d]+\.?[\d]*)', combined)
    if m:
        return min(float(x) for x in m)
    return None


def get_elapsed_sec():
    out, _ = sh("grep time_elapsed " + RUN_LOG + " | tail -1")
    m = re.findall(r'time_elapsed\s*\|\s*(\d+)', out)
    return int(m[-1]) if m else 0


def record(shots, time_min, status, desc):
    row = str(round(shots, 2)) + "\t" + str(round(time_min, 1)) + "\t" + status + "\t" + desc
    sh("echo '" + row + "' >> " + RESULTS_TSV)
    log("  Recorded: " + row)


def launch(tag, preset, lr, ne, clip, ent, entf, sched, seed, baseline, budget):
    # FIX 1: Clear run.log so 'Training completed' from prior run can't fire
    sh("true > " + RUN_LOG)
    log("  run.log cleared")

    env = ("OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1" +
           " EXPERIMENT_TAG=" + tag +
           " LR=" + lr + " N_EPOCHS=" + str(ne) + " CLIP_RANGE=" + clip +
           " ENT_COEF=" + ent + " ENT_COEF_FINAL=" + entf +
           " REWARD_PRESET=" + preset + " LR_SCHEDULE=" + sched +
           " TIME_BUDGET=" + str(budget) + " SEED=" + str(seed) +
           " BASELINE_MODEL=" + baseline)
    cmd = ("nohup bash -c 'ulimit -n 65536; cd " + RL_DIR +
           " && " + env + " bash run_autoresearch.sh' > " + RUN_LOG + " 2>&1 &")
    sh(cmd, timeout=15)
    time.sleep(20)

    # FIX 2: Use 'training.train' — works with null-byte-separated /proc cmdlines
    # head -1 returns lowest PID = training process (started 20s earlier than this pgrep)
    out, _ = sh("pgrep -f 'training.train' | sort -n | head -1")
    return out.strip()


def wait_done(tag, training_pid, timeout_min=55):
    log("  Waiting " + tag + " pid=" + str(training_pid) + " (max " + str(timeout_min) + "min)...")
    for i in range(timeout_min * 2):
        time.sleep(30)
        if is_training_done(training_pid):
            log("  Done ~" + str((i + 1) * 0.5) + "min")
            return True
        if i % 10 == 9:
            log("  [" + str((i + 1) * 0.5) + "min] best=" + str(get_best_shots()))
    log("  TIMEOUT -- killing")
    kill_all_training()
    return False


def run_exp(tag, preset, lr, ne, clip, ent, entf, sched, seed, _, baseline, best, budget=2700):
    log("\n" + "=" * 60)
    log("Exp: " + tag + "  preset=" + preset + " lr=" + lr +
        "(" + sched + ") ne=" + str(ne) + " clip=" + clip + " seed=" + str(seed))
    log("  current_best=" + str(best))

    kill_all_training()

    pid = launch(tag, preset, lr, ne, clip, ent, entf, sched, seed, baseline, budget)
    log("  PID=" + pid)
    if not pid:
        log("  FAILED TO START")
        log(get_log_tail(30))
        record(0.0, 0.0, "crash", tag + ": no pid")
        return best, baseline

    timed_out = not wait_done(tag, pid)
    shots = get_best_shots()
    elapsed = get_elapsed_sec() / 60
    desc = tag + " " + preset + " lr=" + lr + " " + sched + " ne=" + str(ne) + " seed=" + str(seed)
    log("  shots=" + str(shots) + " elapsed=" + str(round(elapsed, 1)) + "min timeout=" + str(timed_out))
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


log("=== Autoresearch v8 -- 20 experiments ===")
log("Fix: pgrep 'training.train' (not 'python.*-m training') + PID liveness check")
log("Baseline: " + str(BEST_SHOTS_INIT) + " shots (phase6a)")

line, _ = sh("grep 'export HF_TOKEN=' ~/.bashrc | sed \"s/.*HF_TOKEN=//;s/[\\\"']//g\" | head -1")
if line:
    os.environ["HF_TOKEN"] = line
    os.environ["HUGGING_FACE_HUB_TOKEN"] = line

sh("echo 'shots\ttime_min\tstatus\tdesc' > " + RESULTS_TSV)

BEST, BASELINE = BEST_SHOTS_INIT, BASELINE_INIT

for exp in QUEUE:
    tag, preset, lr, ne, clip, ent, entf, sched, seed, npc = exp
    BEST, BASELINE = run_exp(tag, preset, lr, ne, clip, ent, entf, sched, seed, npc, BASELINE, BEST)

log("\n=== Done. Final best: " + str(BEST) + " | " + BASELINE + " ===")
out, _ = sh("cat " + RESULTS_TSV)
log("results:\n" + out)
