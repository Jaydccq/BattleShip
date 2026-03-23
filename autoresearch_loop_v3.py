import os, re, subprocess, sys, time

AUTODL_ROOT = "/root/autodl-tmp"
REPO_ROOT   = "/root/autodl-tmp/BattleShip"
RL_DIR      = os.path.join(REPO_ROOT, "rl")
RESULTS_TSV = os.path.join(RL_DIR, "results_v3.tsv")
RUN_LOG     = os.path.join(AUTODL_ROOT, "run.log")

BEST_SHOTS_INIT = 118.26
BASELINE_INIT   = AUTODL_ROOT + "/battleship_models_phase6a/best_model/best_model"

QUEUE = [
    ("v3_01", "efficiency_v2_infogain",         "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v3_02", "efficiency_v2_infogain_015",     "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v3_03", "efficiency_v2_infogain_025",     "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v3_04", "efficiency_v2_infogain",         "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 51, None),
    ("v3_05", "efficiency_v2_infogain",         "5e-6", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v3_06", "efficiency_v2_infogain",         "2e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v3_07", "efficiency_v2_infogain",         "1e-5", 3, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v3_08", "efficiency_v2_infogain",         "1e-5", 1, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v3_09", "efficiency_v2_infogain_miss040", "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v3_10", "efficiency_v2_infogain_sonar020","1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v3_11", "efficiency_v2_infogain_step0015","1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v3_12", "efficiency_v2_infogain_pure",    "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v3_13", "efficiency_v2_infogain",         "1e-5", 2, "0.05", "0.0005", "0.0001", "linear", 42, None),
    ("v3_14", "efficiency_v2_infogain",         "1e-5", 2, "0.03", "0.001",  "0.0002", "linear", 42, None),
    ("v3_15", "efficiency_v2",                  "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v3_16", "ar_miss050",                     "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v3_17", "ar_infogain_035",                "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v3_18", "efficiency_v2_infogain",         "1e-5", 2, "0.05", "0.001",  "0.0002", "cosine", 42, None),
    ("v3_19", "efficiency_v2",                  "5e-6", 2, "0.05", "0.001",  "0.0001", "cosine", 42, None),
]


def log(msg):
    ts = time.strftime("%H:%M:%S")
    print("[" + ts + "] " + msg, flush=True)

def sh(cmd, timeout=30):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.stdout.strip(), r.stderr.strip()

def is_training_done():
    out, _ = sh("pgrep -f training.train | wc -l")
    count = int(out or "0")
    out2, _ = sh("grep -c 'Training completed' " + RUN_LOG + " 2>/dev/null || echo 0")
    return count == 0 or out2.strip() not in ("0", "")

def get_log_tail(n=100):
    out, _ = sh("tail -" + str(n) + " " + RUN_LOG + " 2>/dev/null")
    return out

def get_best_shots():
    tail = get_log_tail(100)
    m = re.findall(r'mean_shots[\s|=]+(\d+\.?\d*)', tail)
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
    env = ("EXPERIMENT_TAG=" + tag +
           " LR=" + lr + " N_EPOCHS=" + str(ne) + " CLIP_RANGE=" + clip +
           " ENT_COEF=" + ent + " ENT_COEF_FINAL=" + entf +
           " REWARD_PRESET=" + preset + " LR_SCHEDULE=" + sched +
           " TIME_BUDGET=" + str(budget) + " SEED=" + str(seed) +
           " BASELINE_MODEL=" + baseline)
    cmd = ("nohup bash -c 'ulimit -n 65536; cd " + RL_DIR +
           " && " + env + " bash run_autoresearch.sh' > " + RUN_LOG + " 2>&1 &")
    sh(cmd, timeout=15)
    time.sleep(10)
    out, _ = sh("pgrep -f training.train | head -1")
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
    sh("pkill -f training.train 2>/dev/null || true")
    time.sleep(5)
    return False

def run_exp(tag, preset, lr, ne, clip, ent, entf, sched, seed, _, baseline, best, budget=2700):
    log("\n" + "=" * 60)
    log("Exp: " + tag + "  preset=" + preset + " lr=" + lr +
        "(" + sched + ") ne=" + str(ne) + " seed=" + str(seed))
    log("  current_best=" + str(best))
    sh("pkill -f training.train 2>/dev/null || true")
    time.sleep(3)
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


log("=== Autoresearch v3 -- NO STOP ===")
log("Baseline: " + str(BEST_SHOTS_INIT) + " shots (phase6a, no_fire_only, enemy_move=0.02)")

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
