#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
AUTODL_ROOT="${AUTODL_ROOT:-/root/autodl-tmp}"
LOG_DIR="${LOG_DIR:-${AUTODL_ROOT}/battleship_logs_phase5}"
TRAIN_LOG="${TRAIN_LOG:-${AUTODL_ROOT}/train_phase5.log}"

# Phase 4 best_model — starting point for Phase 5
PRETRAINED="${PRETRAINED:-${AUTODL_ROOT}/battleship_models_phase4/best_model/best_model}"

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
# Phase 5a: remove reward_adjacency conflict
# Key change vs Phase 4: reward_adjacency 0.5 -> 0.0, reward_sonar -0.2 -> -0.25
# Hypothesis: adjacency reward competes with sonar's global search goal,
# causing over-probing locally. Removing it lets sonar timing emerge naturally.
# ---------------------------------------------------------------------------
echo "=== Phase 5a: Remove adjacency conflict (efficiency_v2) ==="
echo "Loading Phase 4 best model from: ${PRETRAINED}"

PYTHONUNBUFFERED=1 python -m training.train \
  --load_model "${PRETRAINED}" \
  --total_timesteps 5000000 \
  --n_envs 64 \
  --lr 3e-5 \
  --n_steps 512 \
  --batch_size 1024 \
  --n_epochs 3 \
  --gamma 0.995 \
  --clip_range 0.05 \
  --ent_coef 0.003 \
  --ent_coef_final 0.0005 \
  --reward_preset efficiency_v2 \
  --lr_schedule constant \
  --use_reward_norm \
  --no_fire_only \
  --enemy_move_prob 0.02 \
  --enemy_move_max 3 \
  --use_subproc \
  --push_to_hub \
  --progress_bar \
  --model_dir "${AUTODL_ROOT}/battleship_models_phase5a" \
  --log_dir "${LOG_DIR}/phase5a" \
  2>&1 | tee "${TRAIN_LOG}"

PHASE5A_BEST="${AUTODL_ROOT}/battleship_models_phase5a/best_model/best_model"

echo ""
echo "=== Phase 5a done. Evaluate before continuing to 5b: ==="
echo "  python -m evaluation.evaluate --model_path ${PHASE5A_BEST} --no_fire_only"
echo ""
echo "Only run Phase 5b if Phase 5a best_model beats Phase 4 best_model (< 116.9 shots)."
echo "To run Phase 5b:"
echo "  PRETRAINED=${PHASE5A_BEST} bash rl/run_train_phase5b.sh"
