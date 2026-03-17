#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
AUTODL_ROOT="${AUTODL_ROOT:-/root/autodl-tmp}"
MODEL_DIR="${MODEL_DIR:-${AUTODL_ROOT}/battleship_models_bc}"
TRAIN_LOG="${TRAIN_LOG:-${AUTODL_ROOT}/train_bc.log}"

# Phase4 best_model to load for BC fine-tuning (method B)
PHASE4_MODEL="${PHASE4_MODEL:-${AUTODL_ROOT}/battleship_models_phase4/best_model/best_model}"

if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  set -a
  source "${SCRIPT_DIR}/.env"
  set +a
fi

mkdir -p "$(dirname -- "${TRAIN_LOG}")"
cd "${SCRIPT_DIR}"

echo "=== Behavioral Cloning Fine-tuning (Method B: from Phase4 best_model) ==="
echo "Model dir: ${MODEL_DIR}"
echo "Phase4 model: ${PHASE4_MODEL}"

# Method B: load Phase4 best_model, apply BC to strengthen hunt/target pattern.
# Collects with fire_only=False (matching Phase4's 400-action space).
# Expert policy uses fire-only hunt/target labels and never emits sonar.
PYTHONUNBUFFERED=1 python -m training.bc_pretrain \
  --n_rounds 20 \
  --steps_per_round 50000 \
  --epsilon 0.15 \
  --n_epochs 3 \
  --batch_size 1024 \
  --lr 1e-4 \
  --features_dim 256 \
  --no_fire_only \
  --hunt_only \
  --model_dir "${MODEL_DIR}" \
  --seed 42 \
  --device auto \
  --load_model "${PHASE4_MODEL}" \
  2>&1 | tee "${TRAIN_LOG}"

echo ""
echo "=== BC done. Now run PPO fine-tuning: ==="
echo "  PRETRAINED=${MODEL_DIR}/bc_pretrained bash rl/run_train_bc_finetune.sh"
