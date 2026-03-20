#!/usr/bin/env bash
# Autoresearch experiment runner.
# Edit hyperparameters below for each experiment, then commit before running.
# See program.md for the full experiment loop protocol.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${SCRIPT_DIR}/.venv/bin/python}"
RUNS_ROOT="${RUNS_ROOT:-${SCRIPT_DIR}/research/autoresearch_runs}"

if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  set -a; source "${SCRIPT_DIR}/.env"; set +a
fi

cd "${SCRIPT_DIR}"

# ---------------------------------------------------------------------------
# EDIT THESE FOR EACH EXPERIMENT
# ---------------------------------------------------------------------------
BASELINE_MODEL="${BASELINE_MODEL:-${SCRIPT_DIR}/research/mar18_phase5b_30min_runs/20260318-201503-mar18-phase5b-30min-nepoch1-entfinal0002/model/best_model/best_model}"
EXPERIMENT_TAG="${EXPERIMENT_TAG:-mar20-exp}"
RUN_DIR="${RUN_DIR:-${RUNS_ROOT}/${EXPERIMENT_TAG}}"
MODEL_DIR="${MODEL_DIR:-${RUN_DIR}/model}"
LOG_DIR="${LOG_DIR:-${RUN_DIR}/logs}"
SUMMARY_PATH="${SUMMARY_PATH:-${RUN_DIR}/summary.json}"
RUN_LOG="${RUN_LOG:-${RUN_DIR}/run.log}"

TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-5000000}"
N_ENVS="${N_ENVS:-16}"
N_STEPS="${N_STEPS:-512}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
LR="${LR:-1e-5}"
N_EPOCHS="${N_EPOCHS:-1}"
CLIP_RANGE="${CLIP_RANGE:-0.05}"
ENT_COEF="${ENT_COEF:-0.002}"
ENT_COEF_FINAL="${ENT_COEF_FINAL:-0.0002}"
REWARD_PRESET="${REWARD_PRESET:-efficiency_v2_infogain}"
EVAL_FREQ="${EVAL_FREQ:-50000}"
N_EVAL_EPISODES="${N_EVAL_EPISODES:-20}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda}"
USE_SUBPROC="${USE_SUBPROC:-1}"
PROGRESS_BAR="${PROGRESS_BAR:-0}"
TIME_BUDGET="${TIME_BUDGET:-1800}"   # 30 minutes wall clock
# ---------------------------------------------------------------------------

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python interpreter not found or not executable: ${PYTHON_BIN}" >&2
  exit 1
fi

if [[ ! -f "${BASELINE_MODEL}.zip" ]]; then
  echo "Baseline checkpoint missing: ${BASELINE_MODEL}.zip" >&2
  exit 1
fi

mkdir -p "${RUN_DIR}" "${MODEL_DIR}" "${LOG_DIR}"
exec > "${RUN_LOG}" 2>&1

echo "=== Autoresearch: ${EXPERIMENT_TAG} ==="
echo "Baseline: ${BASELINE_MODEL}"
echo "Run dir: ${RUN_DIR}"
echo "Reward: ${REWARD_PRESET} | lr=${LR} | n_epochs=${N_EPOCHS} | clip=${CLIP_RANGE}"
echo "ent_coef: ${ENT_COEF} -> ${ENT_COEF_FINAL} | budget: ${TIME_BUDGET}s"
echo "n_envs=${N_ENVS} | n_steps=${N_STEPS} | batch_size=${BATCH_SIZE} | device=${DEVICE}"
echo ""

CMD=(
  "${PYTHON_BIN}" -m training.train
  --load_model "${BASELINE_MODEL}"
  --total_timesteps "${TOTAL_TIMESTEPS}"
  --max_wall_time_seconds "${TIME_BUDGET}"
  --n_envs "${N_ENVS}"
  --n_steps "${N_STEPS}"
  --batch_size "${BATCH_SIZE}"
  --n_epochs "${N_EPOCHS}"
  --gamma 0.995
  --clip_range "${CLIP_RANGE}"
  --lr "${LR}"
  --ent_coef "${ENT_COEF}"
  --ent_coef_final "${ENT_COEF_FINAL}"
  --reward_preset "${REWARD_PRESET}"
  --eval_freq "${EVAL_FREQ}"
  --n_eval_episodes "${N_EVAL_EPISODES}"
  --seed "${SEED}"
  --device "${DEVICE}"
  --lr_schedule constant
  --use_reward_norm
  --no_fire_only
  --enemy_move_prob 0.02
  --enemy_move_max 3
  --model_dir "${MODEL_DIR}"
  --log_dir "${LOG_DIR}"
  --summary_path "${SUMMARY_PATH}"
  --experiment_tag "${EXPERIMENT_TAG}"
)

if [[ "${USE_SUBPROC}" == "1" ]]; then
  CMD+=(--use_subproc)
fi

if [[ "${PROGRESS_BAR}" == "1" ]]; then
  CMD+=(--progress_bar)
fi

printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n\n'

PYTHONUNBUFFERED=1 "${CMD[@]}"
