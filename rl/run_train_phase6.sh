#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
AUTODL_ROOT="${AUTODL_ROOT:-/root/autodl-tmp}"
LOG_DIR="${LOG_DIR:-${AUTODL_ROOT}/battleship_logs_phase6}"
TRAIN_LOG="${TRAIN_LOG:-${AUTODL_ROOT}/train_phase6.log}"

# Phase 5b best_model (106.9 shots — linear lr + n_epochs=2 + seed=51)
PRETRAINED="${PRETRAINED:-${AUTODL_ROOT}/battleship_models_phase5b/best_model/best_model}"

if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  set -a
  source "${SCRIPT_DIR}/.env"
  set +a
fi

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
if [[ -n "${HF_TOKEN:-}" && -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
fi

# Ensure conda python is on PATH (needed in non-interactive SSH sessions)
CONDA_PYTHON="${CONDA_PYTHON:-}"
for _py in "${CONDA_PYTHON}" /root/miniconda3/bin/python3 /opt/conda/bin/python3 python3 python; do
  if [[ -n "${_py}" ]] && command -v "${_py}" &>/dev/null 2>&1; then
    PYTHON="${_py}"
    break
  elif [[ -x "${_py}" ]]; then
    PYTHON="${_py}"
    break
  fi
done
export PYTHON="${PYTHON:-python3}"
echo "Using Python: ${PYTHON} ($(${PYTHON} --version 2>&1))"

# Source HF_TOKEN from .bashrc if not set
if [[ -z "${HF_TOKEN:-}" ]]; then
  HF_TOKEN=$(grep 'HF_TOKEN=' ~/.bashrc 2>/dev/null | sed 's/.*HF_TOKEN=//;s/"//g;s/'"'"'//g' | head -1) || true
  export HF_TOKEN
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
fi

mkdir -p "$(dirname -- "${TRAIN_LOG}")"
cd "${SCRIPT_DIR}"

# ---------------------------------------------------------------------------
# Phase 6: Long-run consolidation from 106.9 best model
#
# Strategy 6a — Linear LR, 10M steps (consolidate & push further)
#   - Linear decay 5e-6 → 0 over 10M steps (gentle, since model is near-optimal)
#   - n_epochs=2 (proven stable over n_epochs=3)
#   - seed=42 (standard; if 6a plateaus, retry with seed=51)
#
# Strategy 6b — Cosine LR, 10M steps (alternative, try if 6a stalls)
#   - Cosine schedule: warm restart behavior avoids over-decay at end
#   - Same other params; compare final eval against 6a
#
# Rationale:
#   - Model is at 106.9 — still ~7 shots above theoretical optimum (~100)
#   - Linear lr was the key breakthrough; more steps should compound gains
#   - Low lr (5e-6) prevents catastrophic forgetting of learned 106.9 policy
# ---------------------------------------------------------------------------

RUN="${RUN:-6a}"

if [[ "${RUN}" == "6a" ]]; then
  echo "=== Phase 6a: Linear LR long run (10M steps from 106.9 model) ==="
  echo "Loading from: ${PRETRAINED}"

  PYTHONUNBUFFERED=1 "${PYTHON}" -m training.train \
    --load_model "${PRETRAINED}" \
    --total_timesteps 10000000 \
    --n_envs 64 \
    --lr 5e-6 \
    --n_steps 512 \
    --batch_size 1024 \
    --n_epochs 2 \
    --gamma 0.995 \
    --clip_range 0.05 \
    --ent_coef 0.001 \
    --ent_coef_final 0.0001 \
    --reward_preset efficiency_v2 \
    --lr_schedule linear \
    --use_reward_norm \
    --no_fire_only \
    --enemy_move_prob 0.02 \
    --enemy_move_max 3 \
    --use_subproc \
    --push_to_hub \
    --progress_bar \
    --seed 42 \
    --model_dir "${AUTODL_ROOT}/battleship_models_phase6a" \
    --log_dir "${LOG_DIR}/phase6a" \
    2>&1 | tee "${TRAIN_LOG}"

  echo ""
  echo "=== Phase 6a done. Evaluate: ==="
  echo "  python -m evaluation.evaluate --model_path ${AUTODL_ROOT}/battleship_models_phase6a/best_model/best_model --no_fire_only --n_episodes 100"
  echo ""
  echo "If < 106.9: breakthrough! If plateau, run 6b with cosine:"
  echo "  RUN=6b PRETRAINED=${AUTODL_ROOT}/battleship_models_phase6a/best_model/best_model bash rl/run_train_phase6.sh"

elif [[ "${RUN}" == "6b" ]]; then
  echo "=== Phase 6b: Cosine LR long run (10M steps) ==="
  echo "Loading from: ${PRETRAINED}"

  PYTHONUNBUFFERED=1 "${PYTHON}" -m training.train \
    --load_model "${PRETRAINED}" \
    --total_timesteps 10000000 \
    --n_envs 64 \
    --lr 5e-6 \
    --n_steps 512 \
    --batch_size 1024 \
    --n_epochs 2 \
    --gamma 0.995 \
    --clip_range 0.05 \
    --ent_coef 0.001 \
    --ent_coef_final 0.0001 \
    --reward_preset efficiency_v2 \
    --lr_schedule cosine \
    --use_reward_norm \
    --no_fire_only \
    --enemy_move_prob 0.02 \
    --enemy_move_max 3 \
    --use_subproc \
    --push_to_hub \
    --progress_bar \
    --seed 42 \
    --model_dir "${AUTODL_ROOT}/battleship_models_phase6b" \
    --log_dir "${LOG_DIR}/phase6b" \
    2>&1 | tee "${TRAIN_LOG}"

  echo ""
  echo "=== Phase 6b done. Evaluate: ==="
  echo "  python -m evaluation.evaluate --model_path ${AUTODL_ROOT}/battleship_models_phase6b/best_model/best_model --no_fire_only --n_episodes 100"

else
  echo "Unknown RUN=${RUN}. Use RUN=6a or RUN=6b"
  exit 1
fi
