"""
Autoresearch loop v2 — NEVER STOP mode.

Design fixes vs v1:
- Infrastructure files (run_autoresearch.sh) never get git-reset
- git commit/reset ONLY for experiments that add new reward presets
- For hyperparam-only experiments: run directly, no commit/reset
- Baseline measured in-distribution (same enemy_move settings as training eval)
- 45-min time budget (model is highly optimized, needs more time)
"""
import os
import re
import subprocess
import sys
import time

AUTODL_ROOT = "/root/autodl-tmp"
REPO_ROOT = "/root/autodl-tmp/BattleShip"
RL_DIR = os.path.join(REPO_ROOT, "rl")
RESULTS_TSV = os.path.join(RL_DIR, "results.tsv")
RUN_LOG = os.path.join(AUTODL_ROOT, "run.log")
PYTHON = "/root/miniconda3/bin/python3"

# True baseline: from exp1 we know phase5b scores ~124 shots with enemy_move_prob=0.02
# We'll update this after running a proper baseline eval
BEST_SHOTS_INIT = 124.0   # conservative: exp1 gave 124 (with enemy moves)
BASELINE_INIT = f"{AUTODL_ROOT}/battleship_models_phase5b/best_model/best_model"

# ---------------------------------------------------------------------------
# Experiments: (tag, preset, lr, n_epochs, clip, ent_coef, ent_final, sched, seed, new_preset_code)
# new_preset_code=None means existing preset, no commit/reset needed
# new_preset_code="..." means we add a new preset to reward.py, requires commit
# ---------------------------------------------------------------------------
QUEUE = [
    # Tier 1 — existing reward presets, hyperparam variants
    ("mar21_2",  "efficiency_v2_infogain",      "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, None),
    ("mar21_3",  "efficiency_v2_infogain_015",  "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, None),
    ("mar21_4",  "efficiency_v2_infogain_025",  "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, None),
    ("mar21_5",  "efficiency_v2_infogain",      "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 51, None),  # seed=51
    ("mar21_6",  "efficiency_v2_infogain",      "5e-6", 2, "0.05", "0.001", "0.0002", "linear", 42, None),  # half lr
    ("mar21_7",  "efficiency_v2_infogain",      "2e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, None),  # 2x lr
    ("mar21_8",  "efficiency_v2_infogain",      "1e-5", 3, "0.05", "0.001", "0.0002", "linear", 42, None),  # n_epochs=3
    ("mar21_9",  "efficiency_v2_infogain",      "1e-5", 1, "0.05", "0.001", "0.0002", "linear", 42, None),  # n_epochs=1
    ("mar21_10", "efficiency_v2_infogain_miss040","1e-5",2,"0.05","0.001","0.0002","linear",42, None),
    ("mar21_11", "efficiency_v2_infogain_sonar020","1e-5",2,"0.05","0.001","0.0002","linear",42, None),
    ("mar21_12", "efficiency_v2_infogain_step0015","1e-5",2,"0.05","0.001","0.0002","linear",42, None),
    ("mar21_13", "efficiency_v2_infogain_pure", "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, None),
    ("mar21_14", "efficiency_v2_infogain",      "1e-5", 2, "0.05", "0.0005","0.0001", "linear", 42, None),  # lower ent
    ("mar21_15", "efficiency_v2_infogain",      "1e-5", 2, "0.03", "0.001", "0.0002", "linear", 42, None),  # tighter clip
    ("mar21_16", "efficiency_v2",               "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, None),  # no info_gain
    # Tier 2 — presets already in reward.py (uploaded in stable base), no commit needed
    ("mar21_17", "ar_miss050",                  "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, None),
    ("mar21_18", "ar_infogain_035",             "1e-5", 2, "0.05", "0.001", "0.0002", "linear", 42, None),
]


def log(msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def sh(cmd, timeout=30):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.stdout.strip(), r.stderr.strip()


def assert_script_exists():
    """Ensure run_autoresearch.sh exists — re-create from git stash or upload."""
    if not os.path.exists(os.path.join(RL_DIR, "run_autoresearch.sh")):
        log("WARNING: run_autoresearch.sh missing — checking git stash or untracked")
        # try git checkout from the autoresearch/mar21 branch if it was there
        out, err = sh(f"cd {REPO_ROOT} && git show autoresearch/mar21:rl/run_autoresearch.sh > {RL_DIR}/run_autoresearch.sh 2>&1")
        if os.path.exists(os.path.join(RL_DIR, "run_autoresearch.sh")):
            log("  Restored from autoresearch/mar21 branch")
            sh(f"chmod +x {RL_DIR}/run_autoresearch.sh")
        else:
            log(f"  FAILED: {err}")
            return False
    return True


def is_training_done():
    out, _ = sh("pgrep -f 'training.train' | wc -l")
    count = int(out or "0")
    out2, _ = sh(f"grep -c 'Training completed' {RUN_LOG} 2>/dev/null || echo 0")
    return count == 0 or out2.strip() not in ("0", "")


def get_log_tail(n=40):
    out, _ = sh(f"tail -{n} {RUN_LOG} 2>/dev/null")
    return out


def get_best_shots():
    out, _ = sh(f"grep -E 'New best model|eval/mean_shots' {RUN_LOG} 2>/dev/null | tail -20")
    tail = get_log_tail(80)
    combined = out + "\n" + tail
    m = re.findall(r'mean_shots[=\s|]+(\d+\.?\d*)', combined)
    if m:
        return min(float(x) for x in m)
    return None


def get_elapsed_sec():
    out, _ = sh(f"grep 'time_elapsed' {RUN_LOG} | tail -1")
    m = re.findall(r'time_elapsed\s*\|\s*(\d+)', out)
    return int(m[-1]) if m else 0


def git_head():
    out, _ = sh(f"cd {REPO_ROOT} && git rev-parse --short HEAD")
    return out.strip()


def record(commit, shots, time_min, status, desc):
    row = f"{commit}\t{shots:.2f}\t{time_min:.1f}\t{status}\t{desc}"
    sh(f"echo '{row}' >> {RESULTS_TSV}")
    log(f"  Recorded: {row}")


def git_commit_exp(tag, desc):
    out, _ = sh(
        f"cd {REPO_ROOT} && git add rl/training/reward.py rl/results.tsv && "
        f"git commit -m 'autoresearch: {tag} — {desc}' 2>&1"
    )
    log(f"  Committed: {out[:80]}")


def git_reset_one():
    out, _ = sh(f"cd {REPO_ROOT} && git reset --hard HEAD~1 2>&1")
    log(f"  Reset: {out[:80]}")
    # Re-ensure run_autoresearch.sh still exists after reset
    assert_script_exists()


def launch(tag, preset, lr, n_epochs, clip, ent_coef, ent_final, sched, seed, baseline, time_budget=2700):
    env_vars = (
        f"EXPERIMENT_TAG={tag} LR={lr} N_EPOCHS={n_epochs} CLIP_RANGE={clip} "
        f"ENT_COEF={ent_coef} ENT_COEF_FINAL={ent_final} "
        f"REWARD_PRESET={preset} LR_SCHEDULE={sched} "
        f"TIME_BUDGET={time_budget} SEED={seed} "
        f"BASELINE_MODEL={baseline}"
    )
    cmd = f"nohup bash -c 'cd {RL_DIR} && {env_vars} bash run_autoresearch.sh' > {RUN_LOG} 2>&1 &"
    sh(cmd, timeout=15)
    time.sleep(8)
    out, _ = sh("pgrep -f 'training.train' | head -1")
    return out.strip()


def wait_done(tag, timeout_min=50):
    log(f"  Waiting for {tag} (max {timeout_min}min)...")
    for i in range(timeout_min * 2):
        time.sleep(30)
        if is_training_done():
            log(f"  Done after ~{(i+1)*0.5:.0f}min")
            return True
        if i % 10 == 9:
            best = get_best_shots()
            log(f"  [{(i+1)*0.5:.0f}min] best_so_far={best}")
    log(f"  TIMEOUT — killing")
    sh("pkill -f 'training.train' 2>/dev/null || true")
    time.sleep(5)
    return False


def run_exp(tag, preset, lr, n_epochs, clip, ent_coef, ent_final, sched, seed,
            new_preset_code, baseline, best_shots, time_budget=2700):
    log(f"\n{'='*60}")
    log(f"Experiment: {tag}")
    log(f"  preset={preset} lr={lr} ({sched}) ne={n_epochs} seed={seed}")
    log(f"  baseline_path={baseline}")
    log(f"  current_best={best_shots:.2f}")

    if not assert_script_exists():
        log("  FATAL: run_autoresearch.sh missing, cannot run")
        commit = git_head()
        record(commit, 0.0, 0.0, "crash", f"{tag}: script missing")
        return best_shots, baseline

    # If new preset, add to reward.py and commit
    if new_preset_code:
        reward_py = os.path.join(RL_DIR, "training", "reward.py")
        with open(reward_py, "r") as f:
            content = f.read()
        if f'"{preset}"' not in content:
            # Insert before "bc_restore"
            content = content.replace(
                '    # Stage 1 after BC',
                new_preset_code + '    # Stage 1 after BC'
            )
            with open(reward_py, "w") as f:
                f.write(content)
            log(f"  Added preset '{preset}' to reward.py")
        git_commit_exp(tag, f"{preset} lr={lr} {sched} ne={n_epochs}")

    # Kill anything running, then launch
    sh("pkill -f 'training.train' 2>/dev/null || true")
    time.sleep(3)

    pid = launch(tag, preset, lr, n_epochs, clip, ent_coef, ent_final, sched, seed, baseline, time_budget)
    log(f"  PID: {pid}")

    if not pid:
        log("  FAILED TO START")
        log(get_log_tail(20))
        commit = git_head()
        record(commit, 0.0, 0.0, "crash", f"{tag}: {preset} failed to start")
        if new_preset_code:
            git_reset_one()
        return best_shots, baseline

    timed_out = not wait_done(tag, timeout_min=50)
    best = get_best_shots()
    elapsed = get_elapsed_sec() / 60
    commit = git_head()
    desc = f"{tag}: {preset} lr={lr} {sched} ne={n_epochs} seed={seed}"

    log(f"  Result: best={best} elapsed={elapsed:.1f}min timed_out={timed_out}")
    log(get_log_tail(10))

    if best is None or timed_out:
        log("  → CRASH/TIMEOUT")
        record(commit, 0.0, elapsed, "crash", desc)
        if new_preset_code:
            git_reset_one()
        return best_shots, baseline

    if best < best_shots:
        log(f"  → KEEP: {best:.2f} < {best_shots:.2f} ← NEW BEST!")
        record(commit, best, elapsed, "keep", desc)
        if new_preset_code:
            sh(f"cd {REPO_ROOT} && git add rl/results.tsv && git commit --amend --no-edit 2>&1 || true")
        new_bl = f"{AUTODL_ROOT}/autoresearch_{tag}/best_model/best_model"
        return best, new_bl
    else:
        log(f"  → DISCARD: {best:.2f} >= {best_shots:.2f}")
        record(commit, best, elapsed, "discard", desc)
        if new_preset_code:
            git_reset_one()
        return best_shots, baseline


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
log("=== Autoresearch Loop v2 — NEVER STOP ===")
log(f"Baseline: {BEST_SHOTS_INIT} shots | {BASELINE_INIT}")

# Source HF_TOKEN
line, _ = sh("grep 'export HF_TOKEN=' ~/.bashrc | sed \"s/.*HF_TOKEN=//;s/[\\\"']//g\" | head -1")
if line:
    os.environ["HF_TOKEN"] = line
    os.environ["HUGGING_FACE_HUB_TOKEN"] = line
    log(f"HF_TOKEN loaded ({len(line)} chars)")

# Ensure script exists
if not assert_script_exists():
    log("FATAL: cannot find run_autoresearch.sh — upload it first")
    sys.exit(1)

BEST = BEST_SHOTS_INIT
BASELINE = BASELINE_INIT

# Main loop
for exp in QUEUE:
    tag, preset, lr, n_epochs, clip, ent_coef, ent_final, sched, seed, new_preset_code = exp
    BEST, BASELINE = run_exp(
        tag, preset, lr, n_epochs, clip, ent_coef, ent_final, sched, seed,
        new_preset_code, BASELINE, BEST
    )

log("\n=== Queued experiments done ===")
log(f"Final best: {BEST:.2f} | {BASELINE}")
out, _ = sh(f"cat {RESULTS_TSV}")
log("results.tsv:\n" + out)
