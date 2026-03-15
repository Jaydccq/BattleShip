#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
AUTODL_ROOT="${AUTODL_ROOT:-/root/autodl-tmp}"
MODEL_DIR="${MODEL_DIR:-${AUTODL_ROOT}/battleship_models_phase3}"
LOG_DIR="${LOG_DIR:-${AUTODL_ROOT}/battleship_logs_phase3}"
TRAIN_LOG="${TRAIN_LOG:-${AUTODL_ROOT}/train_phase3.log}"

# Phase 2 model path (fire + sonar pretrained weights)
PRETRAINED="${PRETRAINED:-${AUTODL_ROOT}/battleship_models_full/final_model}"

if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  set -a
  source "${SCRIPT_DIR}/.env"
  set +a
fi

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
if [[ -n "${HF_TOKEN:-}" && -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
fi

mkdir -p "$(dirname -- "${TRAIN_LOG}")"
cd "${SCRIPT_DIR}"

echo "=== Phase 3: Fire + Sonar + Enemy Move ==="
echo "Loading pretrained model from: ${PRETRAINED}"

python -m training.train \
  --load_model "${PRETRAINED}" \
  --total_timesteps 10000000 \
  --n_envs 64 \
  --lr 5e-5 \
  --n_steps 512 \
  --batch_size 1024 \
  --n_epochs 3 \
  --gamma 0.995 \
  --clip_range 0.1 \
  --ent_coef 0.01 \
  --ent_coef_final 0.003 \
  --reward_preset sonar \
  --lr_schedule constant \
  --use_reward_norm \
  --no_fire_only \
  --enemy_move_prob 0.02 \
  --enemy_move_max 3 \
  --use_subproc \
  --push_to_hub \
  --progress_bar \
  --model_dir "${MODEL_DIR}" \
  --log_dir "${LOG_DIR}" \
  2>&1 | tee "${TRAIN_LOG}"
