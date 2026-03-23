"""
Autoresearch v10 — parallel execution (3 at a time) + 3h budgets.

Key changes from v9:
1. PARALLEL: Run up to 3 experiments simultaneously.
   Each experiment gets its own log: /root/autodl-tmp/run_{tag}.log
2. LONGER: TIME_BUDGET=10800s (3h) — gives model room to escape the 117-shot plateau
3. NEW PRESETS: v10_step005, v10_hit_strong, v10_hunt, v10_aggressive, v10_balanced
4. N_STEPS exposed: pass N_STEPS env var to run_autoresearch.sh

Strategy:
- Batch A (3 parallel, 3h): same preset + new reward shapes → which signal breaks plateau?
- Batch B (3 parallel, 3h): n_steps=1024, seed=51, hunt mode
- Batch C (3 parallel, 3h): winner variants + long fine-tune from new best
- GPU: RTX 2080 Ti 11GB, 3 experiments × ~1.5GB = ~4.5GB total, within budget
"""
import os, re, subprocess, time

AUTODL_ROOT = "/root/autodl-tmp"
REPO_ROOT   = "/root/autodl-tmp/BattleShip"
RL_DIR      = os.path.join(REPO_ROOT, "rl")
RESULTS_TSV = os.path.join(RL_DIR, "results_v10.tsv")

BEST_SHOTS_INIT = 117.0
BASELINE_INIT   = AUTODL_ROOT + "/autoresearch_v9_01/best_model/best_model"

# Batch structure: each sub-list runs in parallel.
# (tag, preset, lr, ne, clip, ent, entf, sched, seed, n_steps, budget_sec)
BATCHES = [
    # ── Batch A: 3h long training, same hparams, different reward shapes ──
    # Core question: does more time + different reward break through 117?
    [
        ("v10_01", "efficiency_v2_infogain", "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, 512,  10800),
        ("v10_02", "v10_step005",            "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, 512,  10800),
        ("v10_03", "v10_hit_strong",         "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, 512,  10800),
    ],
    # ── Batch B: architecture / training process changes ──
    [
        ("v10_04", "efficiency_v2_infogain", "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, 1024, 10800),
        ("v10_05", "v10_hunt",              "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, 512,  10800),
        ("v10_06", "v10_aggressive",        "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, 512,  10800),
    ],
    # ── Batch C: winner × seeds + balanced preset ──
    # (Tags v10_07–v10_09 will be filled based on Batch A/B results)
    [
        ("v10_07", "efficiency_v2_infogain", "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 51, 512,  10800),
        ("v10_08", "v10_balanced",          "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, 512,  10800),
        ("v10_09", "efficiency_v2_infogain", "5e-6", 2, "0.05", "0.001", "0.0002", "linear", 42, 1024, 10800),
    ],
]

PARALLEL = 3  # max simultaneous experiments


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
    """Return True if this specific experiment has ended."""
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


def launch_one(tag, preset, lr, ne, clip, ent, entf, sched, seed, n_steps, budget, baseline):
    """Launch one experiment; return its training PID."""
    run_log = run_log_for(tag)
    sh("true > " + run_log)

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
    time.sleep(25)  # wait for training process to start

    out, _ = sh("pgrep -f 'training.train' | sort -rn | head -1")
    return out.strip()


def run_batch(batch_idx, batch, baseline, best):
    """Run a batch of experiments in parallel. Return (best_shots, best_baseline)."""
    log("\n" + "=" * 70)
    log("BATCH " + str(batch_idx) + " — " + str(len(batch)) + " experiments in parallel")
    log("  baseline_shots=" + str(best) + "  budget=" + str(batch[0][-1]) + "s each")

    kill_all_training()

    # Launch with stagger to get clean PID capture
    pids = {}
    for exp in batch:
        tag, preset, lr, ne, clip, ent, entf, sched, seed, n_steps, budget = exp
        log("  Launching " + tag + " preset=" + preset + " lr=" + lr +
            " ne=" + str(ne) + " n_steps=" + str(n_steps))
        pid = launch_one(tag, preset, lr, ne, clip, ent, entf, sched, seed, n_steps, budget, baseline)
        log("    PID=" + str(pid))
        if not pid:
            log("    WARNING: no PID for " + tag + ", may have failed to start")
        pids[tag] = pid
        time.sleep(10)  # extra stagger between launches

    # Poll all until done
    budget_sec = max(exp[-1] for exp in batch)
    timeout_min = budget_sec // 60 + 15
    remaining = {tag for tag in pids if pids[tag]}

    log("  Waiting for: " + str(sorted(remaining)))
    for i in range(timeout_min * 2):
        time.sleep(30)
        newly_done = set()
        for tag in remaining:
            if is_training_done(pids[tag], run_log_for(tag)):
                log("  [batch] " + tag + " finished at ~" + str((i + 1) * 0.5) + "min")
                newly_done.add(tag)
        remaining -= newly_done
        if not remaining:
            break
        if i % 20 == 19:  # log every 10 min
            for tag in remaining:
                shots = get_best_shots(run_log_for(tag))
                log("  [" + str((i + 1) * 0.5) + "min] " + tag + " best=" + str(shots))

    if remaining:
        log("  TIMEOUT — killing remaining: " + str(sorted(remaining)))
        kill_all_training()

    # Collect results and update best
    batch_best = best
    batch_baseline = baseline
    for exp in batch:
        tag, preset, lr, ne, _, _, _, sched, seed, n_steps, _ = exp
        run_log = run_log_for(tag)
        shots = get_best_shots(run_log)
        elapsed = get_elapsed_sec(run_log) / 60
        desc = (tag + " " + preset + " lr=" + lr + " " + sched +
                " ne=" + str(ne) + " ns=" + str(n_steps) + " seed=" + str(seed))

        if shots is None:
            log("  " + tag + ": CRASH (no shots recorded)")
            record(0.0, elapsed, "crash", desc)
            continue

        log("  " + tag + ": shots=" + str(shots) + " elapsed=" + str(round(elapsed, 1)) + "min")
        if shots < batch_best:
            log("  *** NEW BEST: " + tag + " " + str(shots) + " < " + str(batch_best))
            batch_best = shots
            batch_baseline = AUTODL_ROOT + "/autoresearch_" + tag + "/best_model/best_model"
            record(shots, elapsed, "keep", desc)
        else:
            log("  DISCARD: " + str(shots) + " >= " + str(batch_best))
            record(shots, elapsed, "discard", desc)

    return batch_best, batch_baseline


log("=== Autoresearch v10 — parallel (3x), 3h budgets, new reward presets ===")
log("Baseline: " + str(BEST_SHOTS_INIT) + " shots (v9_01)")
log("Goal: break through 117-shot plateau toward sub-100")

line, _ = sh("grep 'export HF_TOKEN=' ~/.bashrc | sed \"s/.*HF_TOKEN=//;s/[\\\"']//g\" | head -1")
if line:
    os.environ["HF_TOKEN"] = line
    os.environ["HUGGING_FACE_HUB_TOKEN"] = line

sh("echo 'shots\ttime_min\tstatus\tdesc' > " + RESULTS_TSV)

BEST, BASELINE = BEST_SHOTS_INIT, BASELINE_INIT

for batch_idx, batch in enumerate(BATCHES, 1):
    BEST, BASELINE = run_batch(batch_idx, batch, BASELINE, BEST)

log("\n=== Done. Final best: " + str(BEST) + " | " + BASELINE + " ===")
out, _ = sh("cat " + RESULTS_TSV)
log("results:\n" + out)
