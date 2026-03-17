#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
AUTODL_ROOT="${AUTODL_ROOT:-/root/autodl-tmp}"
LOG_DIR="${LOG_DIR:-${AUTODL_ROOT}/battleship_logs_bc_finetune}"
TRAIN_LOG="${TRAIN_LOG:-${AUTODL_ROOT}/train_bc_finetune.log}"

# BC-enhanced model (output of run_bc_pretrain.sh)
PRETRAINED="${PRETRAINED:-${AUTODL_ROOT}/battleship_models_bc/bc_pretrained}"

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

# ---------------------------------------------------------------------------
# Stage 1: static environment (no enemy move) — restore sonar + target behavior
# BC压低了sonar logits，先在静态环境里让PPO恢复这些能力，避免动态扰动干扰归因
# ---------------------------------------------------------------------------
echo "=== BC Fine-tune Stage 1: Static (no enemy move), restore sonar/target ==="
echo "Loading BC-enhanced model from: ${PRETRAINED}"

PYTHONUNBUFFERED=1 python -m training.train \
  --load_model "${PRETRAINED}" \
  --total_timesteps 5000000 \
  --n_envs 64 \
  --lr 1e-4 \
  --n_steps 512 \
  --batch_size 1024 \
  --n_epochs 3 \
  --gamma 0.995 \
  --clip_range 0.1 \
  --ent_coef 0.02 \
  --ent_coef_final 0.005 \
  --reward_preset bc_restore \
  --lr_schedule constant \
  --use_reward_norm \
  --no_fire_only \
  --enemy_move_prob 0.0 \
  --enemy_move_max 0 \
  --use_subproc \
  --push_to_hub \
  --progress_bar \
  --model_dir "${AUTODL_ROOT}/battleship_models_bc_s1" \
  --log_dir "${LOG_DIR}/stage1" \
  2>&1 | tee "${TRAIN_LOG}"

STAGE1_BEST="${AUTODL_ROOT}/battleship_models_bc_s1/best_model/best_model"

# ---------------------------------------------------------------------------
# Stage 2: dynamic environment (enemy_move=0.02) — full Phase4 config
# ---------------------------------------------------------------------------
echo ""
echo "=== BC Fine-tune Stage 2: Dynamic (enemy_move=0.02) ==="
echo "Loading Stage 1 best model from: ${STAGE1_BEST}"

PYTHONUNBUFFERED=1 python -m training.train \
  --load_model "${STAGE1_BEST}" \
  --total_timesteps 5000000 \
  --n_envs 64 \
  --lr 5e-5 \
  --n_steps 512 \
  --batch_size 1024 \
  --n_epochs 3 \
  --gamma 0.995 \
  --clip_range 0.05 \
  --ent_coef 0.01 \
  --ent_coef_final 0.001 \
  --reward_preset efficiency \
  --lr_schedule constant \
  --use_reward_norm \
  --no_fire_only \
  --enemy_move_prob 0.02 \
  --enemy_move_max 3 \
  --use_subproc \
  --push_to_hub \
  --progress_bar \
  --model_dir "${AUTODL_ROOT}/battleship_models_bc_s2" \
  --log_dir "${LOG_DIR}/stage2" \
  2>&1 | tee -a "${TRAIN_LOG}"
