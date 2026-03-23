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

# Resolve python (conda not on PATH in non-interactive SSH sessions)
PYTHON="${PYTHON:-}"
for _py in "${PYTHON}" /root/miniconda3/bin/python3 /opt/conda/bin/python3 python3 python; do
  if [[ -n "${_py}" && -x "${_py}" ]]; then PYTHON="${_py}"; break; fi
done
export PYTHON="${PYTHON:-python3}"

# Source HF_TOKEN from .bashrc if not already set
if [[ -z "${HF_TOKEN:-}" ]]; then
  HF_TOKEN=$(grep 'export HF_TOKEN=' ~/.bashrc 2>/dev/null | sed "s/.*HF_TOKEN=//;s/[\"']//g" | head -1) || true
  export HF_TOKEN HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
fi

# ---------------------------------------------------------------------------
# EDIT THESE FOR EACH EXPERIMENT
# ---------------------------------------------------------------------------
# Baseline: phase5b best_model — 106.9 shots (linear lr + n_epochs=2 + seed=51)
BASELINE_MODEL="${BASELINE_MODEL:-${AUTODL_ROOT}/battleship_models_phase5b/best_model/best_model}"
EXPERIMENT_TAG="${EXPERIMENT_TAG:-exp}"
MODEL_DIR="${AUTODL_ROOT}/autoresearch_${EXPERIMENT_TAG}"
LOG_DIR="${AUTODL_ROOT}/autoresearch_logs/${EXPERIMENT_TAG}"

LR="${LR:-1e-5}"
N_EPOCHS="${N_EPOCHS:-2}"
CLIP_RANGE="${CLIP_RANGE:-0.05}"
ENT_COEF="${ENT_COEF:-0.001}"
ENT_COEF_FINAL="${ENT_COEF_FINAL:-0.0002}"
REWARD_PRESET="${REWARD_PRESET:-efficiency_v2_infogain}"
# cosine: keeps LR high early then decays gently — better than linear for 10M+ step runs
LR_SCHEDULE="${LR_SCHEDULE:-cosine}"
# TIME_BUDGET=0 means no wall-clock limit; training stops when TOTAL_TIMESTEPS reached
TIME_BUDGET="${TIME_BUDGET:-0}"
# 15M steps gives ~4-8h on AutoDL; captures full cosine decay with policy refinement
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-15000000}"
SEED="${SEED:-51}"          # seed=51 is the only one that broke 109.6 (got 106.9)
N_STEPS="${N_STEPS:-512}"
N_ENVS="${N_ENVS:-64}"
EVAL_FREQ="${EVAL_FREQ:-100000}"   # evaluate every 100K steps (~100 evals total)
N_EVAL_EPISODES="${N_EVAL_EPISODES:-50}"
# ---------------------------------------------------------------------------

echo "=== Autoresearch: ${EXPERIMENT_TAG} ==="
echo "Python: ${PYTHON}"
echo "Baseline: ${BASELINE_MODEL}"
echo "Reward: ${REWARD_PRESET} | lr=${LR} (${LR_SCHEDULE}) | n_epochs=${N_EPOCHS} | clip=${CLIP_RANGE}"
echo "ent_coef: ${ENT_COEF} -> ${ENT_COEF_FINAL} | timesteps: ${TOTAL_TIMESTEPS} | seed: ${SEED}"
echo "n_envs: ${N_ENVS} | n_steps: ${N_STEPS} | eval_freq: ${EVAL_FREQ}"
echo ""

mkdir -p "${MODEL_DIR}" "${LOG_DIR}"

PYTHONUNBUFFERED=1 "${PYTHON}" -m training.train \
  --load_model "${BASELINE_MODEL}" \
  --total_timesteps "${TOTAL_TIMESTEPS}" \
  --max_wall_time_seconds "${TIME_BUDGET}" \
  --n_envs "${N_ENVS}" \
  --n_steps "${N_STEPS}" \
  --batch_size 1024 \
  --n_epochs "${N_EPOCHS}" \
  --gamma 0.995 \
  --clip_range "${CLIP_RANGE}" \
  --lr "${LR}" \
  --ent_coef "${ENT_COEF}" \
  --ent_coef_final "${ENT_COEF_FINAL}" \
  --reward_preset "${REWARD_PRESET}" \
  --lr_schedule "${LR_SCHEDULE}" \
  --eval_freq "${EVAL_FREQ}" \
  --n_eval_episodes "${N_EVAL_EPISODES}" \
  --use_reward_norm \
  --no_fire_only \
  --enemy_move_prob 0.02 \
  --enemy_move_max 3 \
  --seed "${SEED}" \
  --use_subproc \
  --progress_bar \
  --model_dir "${MODEL_DIR}" \
  --log_dir "${LOG_DIR}"
