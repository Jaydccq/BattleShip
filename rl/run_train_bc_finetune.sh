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
# Stage 1: static environment — conservative restore
# 低熵系数(0.003)防止BC植入的search bias被熵正则化打散
# 短训(1.5M)让BC的hunt prior慢慢被RL奖励取代，而不是直接覆盖
# clip_range=0.05 配合低lr(3e-5)，限制震荡，防止clip_fraction过高
# ---------------------------------------------------------------------------
echo "=== BC Fine-tune Stage 1: Static, conservative restore ==="
echo "Loading BC-enhanced model from: ${PRETRAINED}"

PYTHONUNBUFFERED=1 python -m training.train \
  --load_model "${PRETRAINED}" \
  --total_timesteps 1500000 \
  --n_envs 64 \
  --lr 3e-5 \
  --n_steps 512 \
  --batch_size 1024 \
  --n_epochs 2 \
  --gamma 0.995 \
  --clip_range 0.05 \
  --ent_coef 0.003 \
  --ent_coef_final 0.0005 \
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
# Stage 2a: curriculum — mild dynamic (enemy_move=0.005, max=1)
# 先用极小的敌方移动引入distribution shift，让reward norm stats稳定过渡
# ---------------------------------------------------------------------------
echo ""
echo "=== BC Fine-tune Stage 2a: Curriculum mild dynamic (enemy_move=0.005) ==="
echo "Loading Stage 1 best model from: ${STAGE1_BEST}"

PYTHONUNBUFFERED=1 python -m training.train \
  --load_model "${STAGE1_BEST}" \
  --total_timesteps 1500000 \
  --n_envs 64 \
  --lr 3e-5 \
  --n_steps 512 \
  --batch_size 1024 \
  --n_epochs 2 \
  --gamma 0.995 \
  --clip_range 0.05 \
  --ent_coef 0.003 \
  --ent_coef_final 0.0005 \
  --reward_preset efficiency \
  --lr_schedule constant \
  --use_reward_norm \
  --no_fire_only \
  --enemy_move_prob 0.005 \
  --enemy_move_max 1 \
  --use_subproc \
  --push_to_hub \
  --progress_bar \
  --model_dir "${AUTODL_ROOT}/battleship_models_bc_s2a" \
  --log_dir "${LOG_DIR}/stage2a" \
  2>&1 | tee -a "${TRAIN_LOG}"

STAGE2A_BEST="${AUTODL_ROOT}/battleship_models_bc_s2a/best_model/best_model"

# ---------------------------------------------------------------------------
# Stage 2b: curriculum — medium dynamic (enemy_move=0.01, max=2)
# ---------------------------------------------------------------------------
echo ""
echo "=== BC Fine-tune Stage 2b: Curriculum medium dynamic (enemy_move=0.01) ==="
echo "Loading Stage 2a best model from: ${STAGE2A_BEST}"

PYTHONUNBUFFERED=1 python -m training.train \
  --load_model "${STAGE2A_BEST}" \
  --total_timesteps 1500000 \
  --n_envs 64 \
  --lr 3e-5 \
  --n_steps 512 \
  --batch_size 1024 \
  --n_epochs 2 \
  --gamma 0.995 \
  --clip_range 0.05 \
  --ent_coef 0.002 \
  --ent_coef_final 0.0005 \
  --reward_preset efficiency \
  --lr_schedule constant \
  --use_reward_norm \
  --no_fire_only \
  --enemy_move_prob 0.01 \
  --enemy_move_max 2 \
  --use_subproc \
  --push_to_hub \
  --progress_bar \
  --model_dir "${AUTODL_ROOT}/battleship_models_bc_s2b" \
  --log_dir "${LOG_DIR}/stage2b" \
  2>&1 | tee -a "${TRAIN_LOG}"

STAGE2B_BEST="${AUTODL_ROOT}/battleship_models_bc_s2b/best_model/best_model"

# ---------------------------------------------------------------------------
# Stage 2c: full dynamic (enemy_move=0.02, max=3) — matches Phase4 env
# ---------------------------------------------------------------------------
echo ""
echo "=== BC Fine-tune Stage 2c: Full dynamic (enemy_move=0.02) ==="
echo "Loading Stage 2b best model from: ${STAGE2B_BEST}"

PYTHONUNBUFFERED=1 python -m training.train \
  --load_model "${STAGE2B_BEST}" \
  --total_timesteps 1500000 \
  --n_envs 64 \
  --lr 5e-5 \
  --n_steps 512 \
  --batch_size 1024 \
  --n_epochs 3 \
  --gamma 0.995 \
  --clip_range 0.05 \
  --ent_coef 0.002 \
  --ent_coef_final 0.0005 \
  --reward_preset efficiency \
  --lr_schedule constant \
  --use_reward_norm \
  --no_fire_only \
  --enemy_move_prob 0.02 \
  --enemy_move_max 3 \
  --use_subproc \
  --push_to_hub \
  --progress_bar \
  --model_dir "${AUTODL_ROOT}/battleship_models_bc_s2c" \
  --log_dir "${LOG_DIR}/stage2c" \
  2>&1 | tee -a "${TRAIN_LOG}"
