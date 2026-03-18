#!/usr/bin/env bash
# Autoresearch experiment runner.
# Edit hyperparameters below for each experiment, then commit before running.
# See program.md for the full experiment loop protocol.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
AUTODL_ROOT="${AUTODL_ROOT:-/root/autodl-tmp}"

if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  set -a; source "${SCRIPT_DIR}/.env"; set +a
fi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
if [[ -n "${HF_TOKEN:-}" && -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
fi

cd "${SCRIPT_DIR}"

# ---------------------------------------------------------------------------
# EDIT THESE FOR EACH EXPERIMENT
# ---------------------------------------------------------------------------
BASELINE_MODEL="${BASELINE_MODEL:-${AUTODL_ROOT}/battleship_models_phase5a/best_model/best_model}"
EXPERIMENT_TAG="${EXPERIMENT_TAG:-exp}"
MODEL_DIR="${AUTODL_ROOT}/autoresearch_${EXPERIMENT_TAG}"
LOG_DIR="${AUTODL_ROOT}/autoresearch_logs/${EXPERIMENT_TAG}"

LR="${LR:-1e-5}"
N_EPOCHS="${N_EPOCHS:-2}"
CLIP_RANGE="${CLIP_RANGE:-0.05}"
ENT_COEF="${ENT_COEF:-0.002}"
ENT_COEF_FINAL="${ENT_COEF_FINAL:-0.0005}"
REWARD_PRESET="${REWARD_PRESET:-efficiency_v2_infogain}"
TIME_BUDGET="${TIME_BUDGET:-1800}"   # 30 minutes wall clock
# ---------------------------------------------------------------------------

echo "=== Autoresearch: ${EXPERIMENT_TAG} ==="
echo "Baseline: ${BASELINE_MODEL}"
echo "Reward: ${REWARD_PRESET} | lr=${LR} | n_epochs=${N_EPOCHS} | clip=${CLIP_RANGE}"
echo "ent_coef: ${ENT_COEF} -> ${ENT_COEF_FINAL} | budget: ${TIME_BUDGET}s"
echo ""

mkdir -p "${MODEL_DIR}" "${LOG_DIR}"

PYTHONUNBUFFERED=1 python -m training.train \
  --load_model "${BASELINE_MODEL}" \
  --max_wall_time_seconds "${TIME_BUDGET}" \
  --n_envs 64 \
  --n_steps 512 \
  --batch_size 1024 \
  --n_epochs "${N_EPOCHS}" \
  --gamma 0.995 \
  --clip_range "${CLIP_RANGE}" \
  --lr "${LR}" \
  --ent_coef "${ENT_COEF}" \
  --ent_coef_final "${ENT_COEF_FINAL}" \
  --reward_preset "${REWARD_PRESET}" \
  --lr_schedule constant \
  --use_reward_norm \
  --no_fire_only \
  --enemy_move_prob 0.02 \
  --enemy_move_max 3 \
  --use_subproc \
  --progress_bar \
  --model_dir "${MODEL_DIR}" \
  --log_dir "${LOG_DIR}"
