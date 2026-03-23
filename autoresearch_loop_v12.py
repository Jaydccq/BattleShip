"""
Autoresearch v12 — Behavioral Cloning + RL fine-tune.

Root cause of v9-v11 failure:
  v9_01 (117 shots) is a local optimum. Fine-tuning from it with ANY reward
  oscillates at 117-121 (confirmed across v9_10-v11_01). The optimizer cannot
  escape a basin of attraction via PPO gradient steps alone.

New strategy — two-phase pipeline:
  Phase 1: BC pretrain (bc_pretrain.py, ~1h)
    - Expert: hunt = argmax(occupancy probability), target = fire adjacent to unsunk hits
    - 30 rounds x 50k steps = 1.5M supervised examples
    - Expected eval: ~60-75 shots (near-optimal human strategy without RL noise)
    - Trains CNN + actor head via cross-entropy; critic stays random (OK)

  Phase 2: RL fine-tune from BC checkpoint (not from v9_01)
    - Completely different policy-space starting point
    - RL now refines the BC hunt/target strategy with game rewards
    - efficiency_v2_infogain reward (best proven shape from v9)
    - 20h budget to fully exploit the better initialization

Why this works:
  BC teaches the network WHERE ships likely are (occupancy) and HOW to exploit
  hits (adjacent firing). RL then learns WHEN to sonar vs fire and optimizes
  the exact trade-offs. Starting from BC avoids the 117-shot attractor entirely.
"""
import os, re, subprocess, time

AUTODL_ROOT    = "/root/autodl-tmp"
REPO_ROOT      = "/root/autodl-tmp/BattleShip"
RL_DIR         = os.path.join(REPO_ROOT, "rl")
BC_MODEL_DIR   = AUTODL_ROOT + "/bc_pretrain_v12"
BC_MODEL_PATH  = BC_MODEL_DIR + "/bc_pretrained"   # SB3 appends .zip on save
RESULTS_TSV    = os.path.join(RL_DIR, "results_v12.tsv")

# ── RL queue (run sequentially after BC) ─────────────────────────────────────
# clip=0.05 (same as v9_01 best) to protect BC policy from early RL noise.
# LR=1e-5: gentle fine-tune so BC hunt/target behavior is retained.
# 20h per run: BC gives a much better starting point so longer time is well-spent.
# (tag, preset, lr, ne, clip, ent, entf, sched, seed, n_steps, budget_sec)
QUEUE = [
    ("v12_01", "efficiency_v2_infogain", "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, 512, 72000),
    ("v12_02", "v10_hit_strong",         "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, 512, 72000),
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
    sh("pkill -9 -f 'autoresearch_loop' 2>/dev/null || true")
    sh("pkill -9 -f 'training.train' 2>/dev/null || true")
    sh("pkill -9 -f 'training.bc_pretrain' 2>/dev/null || true")
    sh("pkill -9 -f 'resource_tracker' 2>/dev/null || true")
    sh("pkill -9 -f 'forkserver' 2>/dev/null || true")
    sh("pkill -9 -f 'run_autoresearch.sh' 2>/dev/null || true")
    time.sleep(10)
    out, _ = sh("ps aux | grep python | grep -v grep | grep -v tensorboard | grep -v jupyter | grep -v data_server | wc -l")
    log("  Python procs after cleanup: " + out)


def is_pid_alive(pid):
    out, _ = sh("test -e /proc/" + str(pid) + " && echo alive || echo dead")
    return out.strip() == "alive"


def get_best_shots(run_log):
    out, _ = sh("grep -E 'mean_shots' " + run_log + " 2>/dev/null | tail -20")
    out2, _ = sh("tail -100 " + run_log + " 2>/dev/null")
    m = re.findall(r'mean_shots[\s|]+([\d]+\.?[\d]*)', out + "\n" + out2)
    return min(float(x) for x in m) if m else None


def get_elapsed_sec(run_log):
    out, _ = sh("grep time_elapsed " + run_log + " | tail -1")
    m = re.findall(r'time_elapsed\s*\|\s*(\d+)', out)
    return int(m[-1]) if m else 0


def record(shots, time_min, status, desc):
    row = str(round(shots, 2)) + "\t" + str(round(time_min, 1)) + "\t" + status + "\t" + desc
    sh("echo '" + row + "' >> " + RESULTS_TSV)
    log("  Recorded: " + row)


# ─── Step 1: Kill v11 ────────────────────────────────────────────────────────
log("=== Autoresearch v12 — BC pretrain + RL fine-tune ===")
log("Strategy: escape 117-shot local optimum via BC initialization")
log("")
log("Step 1: Kill all existing training (v11 + orphans)")
kill_all_training()

# ─── Step 2: BC Pretrain ─────────────────────────────────────────────────────
log("")
log("Step 2: BC pretrain from scratch")
log("  30 rounds x 50k steps = 1.5M expert labels")
log("  Expert: hunt=argmax(occupancy)  target=adjacent-to-hit")
log("  Output: " + BC_MODEL_PATH)

bc_log = AUTODL_ROOT + "/run_v12_bc.log"
sh("true > " + bc_log)

# Resolve python binary (conda not on PATH in non-interactive SSH)
PYTHON = "python3"
for _py in ("/root/miniconda3/bin/python3", "/opt/conda/bin/python3", "python3"):
    out, _ = sh("command -v " + _py + " 2>/dev/null && echo ok || echo no")
    if "ok" in out:
        out2, _ = sh("command -v " + _py)
        PYTHON = out2 if out2 else _py
        break

log("  Python: " + PYTHON)

bc_cmd = (
    "nohup bash -c '"
    "ulimit -n 65536; "
    "cd " + RL_DIR + " && "
    "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
    "PYTHONUNBUFFERED=1 " + PYTHON + " -m training.bc_pretrain "
    "--no_fire_only "
    "--n_rounds 30 "
    "--steps_per_round 50000 "
    "--epsilon 0.1 "
    "--n_epochs 5 "
    "--batch_size 1024 "
    "--lr 1e-4 "
    "--features_dim 256 "
    "--model_dir " + BC_MODEL_DIR + " "
    "--seed 42 "
    "--device auto"
    "' > " + bc_log + " 2>&1 &"
)
sh(bc_cmd, timeout=15)
time.sleep(5)

out, _ = sh("pgrep -f 'training.bc_pretrain' | sort -n | head -1")
bc_pid = out.strip()
log("  BC PID: " + bc_pid)

if not bc_pid:
    log("  ERROR: BC pretrain failed to start!")
    log("  Check: tail -30 " + bc_log)
    exit(1)

# Wait for BC to finish (max 2h), log progress every 10min
log("  Waiting for BC (max 120min)...")
for i in range(120 * 2):   # poll every 30s
    time.sleep(30)
    if not is_pid_alive(bc_pid):
        log("  BC finished at ~" + str(round((i + 1) * 0.5, 1)) + "min")
        break
    if i % 20 == 19:
        out, _ = sh("grep 'Round' " + bc_log + " 2>/dev/null | tail -1")
        log("  [BC " + str(round((i + 1) * 0.5, 1)) + "min] " + (out or "waiting..."))
else:
    log("  BC TIMEOUT after 120min — check " + bc_log)
    kill_all_training()
    exit(1)

# Verify BC model was saved
out, _ = sh("test -f " + BC_MODEL_PATH + ".zip && echo ok || echo missing")
if out.strip() != "ok":
    log("  ERROR: BC model not at " + BC_MODEL_PATH + ".zip")
    log("  Last 30 lines of BC log:")
    out2, _ = sh("tail -30 " + bc_log)
    log(out2)
    exit(1)

out, _ = sh("grep 'BC policy eval' " + bc_log + " 2>/dev/null")
log("  BC result: " + (out or "(not found in log)"))
log("  BC model saved: " + BC_MODEL_PATH)

# ─── Step 3: RL fine-tune from BC ────────────────────────────────────────────
log("")
log("Step 3: RL fine-tune from BC checkpoint (not from v9_01)")
sh("echo 'shots\ttime_min\tstatus\tdesc' > " + RESULTS_TSV)

BEST     = 200.0          # Start high — BC puts us in new territory
BASELINE = BC_MODEL_PATH  # Load BC model, not the old v9_01

for exp in QUEUE:
    tag, preset, lr, ne, clip, ent, entf, sched, seed, n_steps, budget = exp
    log("\n" + "=" * 60)
    log("Exp: " + tag + "  preset=" + preset + " lr=" + lr +
        " ne=" + str(ne) + " n_steps=" + str(n_steps) + " seed=" + str(seed))
    log("  budget=" + str(budget) + "s (" + str(budget // 3600) + "h)  current_best=" + str(BEST))
    log("  baseline: " + BASELINE)

    kill_all_training()

    run_log = run_log_for(tag)
    sh("true > " + run_log)

    env_vars = (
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
        " BASELINE_MODEL=" + BASELINE
    )
    cmd = (
        "nohup bash -c 'ulimit -n 65536; cd " + RL_DIR +
        " && " + env_vars + " bash run_autoresearch.sh' > " + run_log + " 2>&1 &"
    )
    sh(cmd, timeout=15)
    time.sleep(25)

    out, _ = sh("pgrep -f 'training.train' | sort -n | head -1")
    pid = out.strip()
    log("  PID=" + str(pid))

    if not pid:
        log("  FAILED TO START — check " + run_log)
        record(0.0, 0.0, "crash", tag + ": no pid")
        continue

    timeout_min = budget // 60 + 15
    log("  Waiting " + tag + " pid=" + str(pid) + " (max " + str(timeout_min) + "min)...")
    timed_out = True
    for i in range(timeout_min * 2):  # poll every 30s
        time.sleep(30)
        if not is_pid_alive(pid):
            log("  Done at ~" + str(round((i + 1) * 0.5, 1)) + "min")
            timed_out = False
            break
        # Also check Training completed marker
        out2, _ = sh("grep -q 'Training completed' " + run_log + " 2>/dev/null && echo done || echo running")
        if out2.strip() == "done":
            log("  Training completed marker at ~" + str(round((i + 1) * 0.5, 1)) + "min")
            timed_out = False
            break
        if i % 20 == 19:  # every 10min
            log("  [" + str(round((i + 1) * 0.5, 1)) + "min] best=" + str(get_best_shots(run_log)))

    if timed_out:
        log("  TIMEOUT — killing")
        kill_all_training()

    shots = get_best_shots(run_log)
    elapsed = get_elapsed_sec(run_log) / 60
    desc = tag + " " + preset + " lr=" + lr + " ne=" + str(ne) + " ns=" + str(n_steps) + " from_bc"
    log("  shots=" + str(shots) + " elapsed=" + str(round(elapsed, 1)) + "min timeout=" + str(timed_out))

    if shots is None or timed_out:
        record(0.0, elapsed, "crash", desc)
        continue

    if shots < BEST:
        log("  NEW BEST: " + str(shots) + " < " + str(BEST))
        record(shots, elapsed, "keep", desc)
        BEST = shots
        BASELINE = AUTODL_ROOT + "/autoresearch_" + tag + "/best_model/best_model"
    else:
        log("  DISCARD: " + str(shots) + " >= " + str(BEST))
        record(shots, elapsed, "discard", desc)

    if BEST < 100.0:
        log("  *** SUB-100 ACHIEVED: " + str(BEST) + " shots! Stopping. ***")
        break

log("\n=== Done. Final best: " + str(BEST) + " | " + BASELINE + " ===")
out, _ = sh("cat " + RESULTS_TSV)
log("results:\n" + out)
