#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
AUTODL_ROOT="${AUTODL_ROOT:-/root/autodl-tmp}"
MODEL_DIR="${MODEL_DIR:-${AUTODL_ROOT}/battleship_models}"
LOG_DIR="${LOG_DIR:-${AUTODL_ROOT}/battleship_logs}"
TRAIN_LOG="${TRAIN_LOG:-${AUTODL_ROOT}/train.log}"

if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/.env"
  set +a
fi

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
if [[ -n "${HF_TOKEN:-}" && -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
fi

if [[ -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
  echo "HF_TOKEN or HUGGING_FACE_HUB_TOKEN must be set in the environment or ${SCRIPT_DIR}/.env" >&2
  exit 1
fi

mkdir -p "$(dirname -- "${TRAIN_LOG}")"
cd "${SCRIPT_DIR}"

python -m training.train \
  --total_timesteps 20000000 \
  --n_envs 64 \
  --lr 2.5e-4 \
  --n_steps 512 \
  --batch_size 1024 \
  --n_epochs 3 \
  --gamma 0.995 \
  --clip_range 0.15 \
  --ent_coef 0.01 \
  --ent_coef_final 0.001 \
  --reward_preset converge \
  --lr_schedule constant \
  --use_reward_norm \
  --fire_only \
  --use_subproc \
  --push_to_hub \
  --progress_bar \
  --model_dir "${MODEL_DIR}" \
  --log_dir "${LOG_DIR}" \
  2>&1 | tee "${TRAIN_LOG}"
