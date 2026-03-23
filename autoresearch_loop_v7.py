"""
Autoresearch v7 — fixes is_training_done() false-positive bug from v6.

Root cause of v6 all-crashes: run.log still had "Training completed" from
the previous orphan experiment (v5_15) when the first 30-sec poll fired.
The nohup redirect truncates run.log, but grep fires before that happens
if the process table is momentarily empty.

Fixes applied:
  1. Explicitly truncate run.log at the START of launch() so "Training
     completed" from any prior run is gone before is_training_done() polls.
  2. Use pgrep -f 'python.*-m training' (not 'training.train') so the bash
     subprocess running pgrep does NOT self-match (bash != python).

Queue: 20 experiments — core configs never fairly measured + new presets
       from program.md idea space (infogain variants, lr/epoch combos,
       clip range, new reward shapes like ar_sonar030 / ar_win15).
"""
import os, re, subprocess, sys, time

AUTODL_ROOT = "/root/autodl-tmp"
REPO_ROOT   = "/root/autodl-tmp/BattleShip"
RL_DIR      = os.path.join(REPO_ROOT, "rl")
RESULTS_TSV = os.path.join(RL_DIR, "results_v7.tsv")
RUN_LOG     = os.path.join(AUTODL_ROOT, "run.log")

BEST_SHOTS_INIT = 118.26
BASELINE_INIT   = AUTODL_ROOT + "/battleship_models_phase6a/best_model/best_model"

# (tag, preset, lr, n_epochs, clip, ent_coef, ent_coef_final, sched, seed, _)
QUEUE = [
    # --- Core experiments: efficiency_v2_infogain family (never fairly measured) ---
    ("v7_01", "efficiency_v2_infogain",          "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v7_02", "efficiency_v2_infogain_025",      "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v7_03", "efficiency_v2_infogain_miss040",  "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v7_04", "efficiency_v2_infogain_sonar020", "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    # --- LR variants of core preset ---
    ("v7_05", "efficiency_v2_infogain",          "5e-6", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v7_06", "efficiency_v2_infogain",          "8e-6", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v7_07", "efficiency_v2_infogain",          "2e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    # --- Epoch variants ---
    ("v7_08", "efficiency_v2_infogain",          "1e-5", 3, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v7_09", "efficiency_v2_infogain",          "1e-5", 1, "0.05", "0.001",  "0.0002", "linear", 42, None),
    # --- Clip range variants ---
    ("v7_10", "efficiency_v2_infogain",          "1e-5", 2, "0.03", "0.001",  "0.0002", "linear", 42, None),
    ("v7_11", "efficiency_v2_infogain",          "1e-5", 2, "0.08", "0.001",  "0.0002", "linear", 42, None),
    # --- New untested reward presets ---
    ("v7_12", "efficiency_v2_infogain_step0025", "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v7_13", "ar_sonar030",                     "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v7_14", "ar_miss050_infogain030",          "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v7_15", "ar_win15",                        "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
    # --- Entropy tuning ---
    ("v7_16", "efficiency_v2_infogain",          "1e-5", 2, "0.05", "0.0005", "0.0001", "linear", 42, None),
    # --- Second seeds for core preset ---
    ("v7_17", "efficiency_v2_infogain",          "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 51, None),
    ("v7_18", "efficiency_v2_infogain",          "1e-5", 2, "0.05", "0.001",  "0.0002", "linear", 99, None),
    # --- Tier 3 combinations ---
    ("v7_19", "efficiency_v2_infogain",          "8e-6", 3, "0.05", "0.001",  "0.0002", "linear", 42, None),
    ("v7_20", "efficiency_v2_infogain_miss040",  "5e-6", 2, "0.05", "0.001",  "0.0002", "linear", 42, None),
]


def log(msg):
    ts = time.strftime("%H:%M:%S")
    print("[" + ts + "] " + msg, flush=True)


def sh(cmd, timeout=30):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.stdout.strip(), r.stderr.strip()


def kill_all_training():
    sh("pkill -9 -f 'python.*-m training' 2>/dev/null || true")
    sh("pkill -9 -f 'resource_tracker' 2>/dev/null || true")
    sh("pkill -9 -f 'forkserver' 2>/dev/null || true")
    sh("pkill -9 -f 'run_autoresearch.sh' 2>/dev/null || true")
    time.sleep(10)
    out, _ = sh("ps aux | grep python | grep -v grep | grep -v tensorboard | grep -v jupyter | grep -v data_server | wc -l")
    log("  Python procs after cleanup: " + out)


def is_training_done():
    # FIX: use 'python.*-m training' to avoid bash self-match
    out, _ = sh("pgrep -f 'python.*-m training' | wc -l")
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
    # FIX: truncate run.log BEFORE launching so "Training completed" from any
    # prior experiment is gone before is_training_done() polls at 30s.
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
    time.sleep(20)  # Give training time to initialize 64 envs
    # FIX: match only actual python training process, not bash/sh
    out, _ = sh("pgrep -f 'python.*-m training' | head -1")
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


log("=== Autoresearch v7 -- 20 experiments, fixed is_training_done() ===")
log("Fixes: (1) clear run.log before launch, (2) pgrep python.*-m training")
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
