"""
Autoresearch v5 — re-runs v4_01-v4_10 which all crashed due to
transient OS process-table issue, plus new Tier-3 experiments.
Starts from the best model found in v4.
"""
import os, re, subprocess, sys, time

AUTODL_ROOT = "/root/autodl-tmp"
REPO_ROOT   = "/root/autodl-tmp/BattleShip"
RL_DIR      = os.path.join(REPO_ROOT, "rl")
RESULTS_TSV = os.path.join(RL_DIR, "results_v5.tsv")
RUN_LOG     = os.path.join(AUTODL_ROOT, "run.log")

# Will be set dynamically from v4 results
BEST_SHOTS_INIT = 118.26
BASELINE_INIT   = AUTODL_ROOT + "/battleship_models_phase6a/best_model/best_model"

# Re-run the v4_01-v4_10 experiments that crashed due to system instability
# Plus additional experiments based on v4 results
QUEUE = [
    # Re-runs of v4_01-v4_10 (same configs, all previously crashed)
    ("v5_01", "efficiency_v2_infogain",         "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v5_02", "efficiency_v2_infogain_015",     "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v5_03", "efficiency_v2_infogain_025",     "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v5_04", "efficiency_v2_infogain",         "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 51, None),
    ("v5_05", "efficiency_v2_infogain",         "5e-6", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v5_06", "efficiency_v2_infogain",         "2e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v5_07", "efficiency_v2_infogain",         "1e-5", 3, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v5_08", "efficiency_v2_infogain",         "1e-5", 1, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v5_09", "efficiency_v2_infogain_miss040", "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v5_10", "efficiency_v2_infogain_sonar020","1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    # Tier-3: new combos based on best v4 winner
    ("v5_11", "efficiency_v2_infogain",         "7e-6", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v5_12", "efficiency_v2_infogain",         "1e-5", 2, "0.04", "0.001",  "0.0002", "linear", 42, None),
    ("v5_13", "efficiency_v2_infogain",         "1e-5", 2, "0.05", "0.0008", "0.0001", "linear", 42, None),
    ("v5_14", "efficiency_v2_infogain_miss040", "5e-6", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v5_15", "ar_miss050",                     "5e-6", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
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
    sh("pkill -9 -f 'run_autoresearch' 2>/dev/null || true")
    time.sleep(10)  # Longer sleep to allow OS to fully reclaim process table entries
    out, _ = sh("ps aux | grep python | grep -v grep | grep -v tensorboard | grep -v jupyter | grep -v data_server | wc -l")
    log("  Python procs after cleanup: " + out)


def is_training_done():
    out, _ = sh("pgrep -f 'training.train' | wc -l")
    count = int(out or "0")
    out2, _ = sh("grep -c 'Training completed' " + RUN_LOG + " 2>/dev/null || echo 0")
    return count == 0 or out2.strip() not in ("0", "")


def get_log_tail(n=100):
    out, _ = sh("tail -" + str(n) + " " + RUN_LOG + " 2>/dev/null")
    return out


def get_best_shots():
    out, _ = sh("grep -E 'mean_shots' " + RUN_LOG + " 2>/dev/null | tail -20")
    tail = get_log_tail(100)
    combined = out + "\n" + tail
    m = re.findall(r'mean_shots[\s|=]+([\d]+\.?[\d]*)', combined)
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


def load_best_from_v4():
    """Find the best model from v4 results to use as baseline."""
    out, _ = sh("cat " + AUTODL_ROOT + "/BattleShip/rl/results_v4.tsv 2>/dev/null | grep keep | sort -k1 -n | head -1")
    if out:
        parts = out.split("\t")
        if len(parts) >= 4:
            shots = float(parts[0])
            desc = parts[3]
            # Extract tag from desc: "v4_XX preset lr ..."
            tag = desc.split()[0]
            model_path = AUTODL_ROOT + "/autoresearch_" + tag + "/best_model/best_model"
            out2, _ = sh("ls " + model_path + ".zip 2>/dev/null")
            if out2:
                log("  Using v4 best model: " + tag + " (" + str(shots) + " shots)")
                return shots, model_path
    log("  No v4 improvements found, using phase6a baseline")
    return BEST_SHOTS_INIT, BASELINE_INIT


def launch(tag, preset, lr, ne, clip, ent, entf, sched, seed, baseline, budget):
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
    time.sleep(15)  # Longer wait to ensure workers fully initialize
    out, _ = sh("pgrep -f 'training.train' | head -1")
    return out.strip()


def wait_done(tag, timeout_min=55):
    log("  Waiting " + tag + " (max " + str(timeout_min) + "min)...")
    for i in range(timeout_min * 2):
        time.sleep(30)
        if is_training_done():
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
        "(" + sched + ") ne=" + str(ne) + " seed=" + str(seed))
    log("  current_best=" + str(best))

    kill_all_training()

    pid = launch(tag, preset, lr, ne, clip, ent, entf, sched, seed, baseline, budget)
    log("  PID=" + pid)
    if not pid:
        log("  FAILED TO START")
        log(get_log_tail(20))
        record(0.0, 0.0, "crash", tag + ": no pid")
        return best, baseline

    timed_out = not wait_done(tag)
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


log("=== Autoresearch v5 -- re-run v4_01-10 + Tier-3 ===")

line, _ = sh("grep 'export HF_TOKEN=' ~/.bashrc | sed \"s/.*HF_TOKEN=//;s/[\\\"']//g\" | head -1")
if line:
    os.environ["HF_TOKEN"] = line
    os.environ["HUGGING_FACE_HUB_TOKEN"] = line

sh("echo 'shots\ttime_min\tstatus\tdesc' > " + RESULTS_TSV)

# Use best model from v4 if available
BEST, BASELINE = load_best_from_v4()
log("Starting with: best=" + str(BEST) + " baseline=" + BASELINE)

for exp in QUEUE:
    tag, preset, lr, ne, clip, ent, entf, sched, seed, npc = exp
    BEST, BASELINE = run_exp(tag, preset, lr, ne, clip, ent, entf, sched, seed, npc, BASELINE, BEST)

log("\n=== Done. Final best: " + str(BEST) + " | " + BASELINE + " ===")
out, _ = sh("cat " + RESULTS_TSV)
log("results:\n" + out)
