#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
AUTODL_ROOT="${AUTODL_ROOT:-/root/autodl-tmp}"
LOG_DIR="${LOG_DIR:-${AUTODL_ROOT}/battleship_logs_phase5}"
TRAIN_LOG="${TRAIN_LOG:-${AUTODL_ROOT}/train_phase5b.log}"

# Phase 5a best_model — only run if 5a beat Phase 4
PRETRAINED="${PRETRAINED:-${AUTODL_ROOT}/battleship_models_phase5a/best_model/best_model}"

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
# Phase 5b: information-gain sonar reward
# Replaces flat sonar_ship bonus with new_unknown_cells * density bonus.
# This directly rewards scanning uncharted high-density regions rather than
# re-scanning known areas.
# Only run if Phase 5a showed improvement over Phase 4.
# ---------------------------------------------------------------------------
echo "=== Phase 5b: Information-gain sonar reward (efficiency_v2_infogain) ==="
echo "Loading Phase 5a best model from: ${PRETRAINED}"

PYTHONUNBUFFERED=1 python -m training.train \
  --load_model "${PRETRAINED}" \
  --total_timesteps 1500000 \
  --n_envs 64 \
  --lr 1e-5 \
  --n_steps 512 \
  --batch_size 1024 \
  --n_epochs 2 \
  --gamma 0.995 \
  --clip_range 0.05 \
  --ent_coef 0.002 \
  --ent_coef_final 0.0005 \
  --reward_preset efficiency_v2_infogain \
  --lr_schedule constant \
  --use_reward_norm \
  --no_fire_only \
  --enemy_move_prob 0.02 \
  --enemy_move_max 3 \
  --use_subproc \
  --push_to_hub \
  --progress_bar \
  --model_dir "${AUTODL_ROOT}/battleship_models_phase5b" \
  --log_dir "${LOG_DIR}/phase5b" \
  2>&1 | tee "${TRAIN_LOG}"

echo ""
echo "=== Phase 5b probe done. Evaluate: ==="
echo "  python -m evaluation.evaluate --model_path ${AUTODL_ROOT}/battleship_models_phase5b/best_model/best_model --no_fire_only"
echo "If best_model beats Phase 5a (< 116.4 shots), extend to 5M:"
echo "  PRETRAINED=${AUTODL_ROOT}/battleship_models_phase5b/best_model/best_model total_timesteps=5000000 bash rl/run_train_phase5b.sh"
