#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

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

cd "${SCRIPT_DIR}"

normalize_research_relative_path() {
  local path_value="${1:-}"
  if [[ -z "${path_value}" || "${path_value}" = /* ]]; then
    printf '%s\n' "${path_value}"
    return
  fi
  while [[ "${path_value}" == research/* ]]; do
    path_value="${path_value#research/}"
  done
  printf '%s\n' "${path_value}"
}

resolve_best_run_model() {
  local python_exe="$1"
  local best_run_path="$2"
  "${python_exe}" - "${best_run_path}" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        payload = json.load(handle)
except Exception:
    sys.exit(0)

value = str(payload.get("best_model_path", "")).strip()
if value:
    print(value)
PY
}

PYTHON_EXE="${PYTHON_EXE:-}"
if [[ -z "${PYTHON_EXE}" ]]; then
  if [[ -x "${SCRIPT_DIR}/.venv/bin/python" ]]; then
    PYTHON_EXE="${SCRIPT_DIR}/.venv/bin/python"
  else
    PYTHON_EXE="python3"
  fi
fi

TAG="${TAG:-$(date +%Y%m%d-%H%M)}"
DESCRIPTION="${DESCRIPTION:-}"
BASELINE_MODEL="${BASELINE_MODEL:-}"
BASELINE_REPO_ID="${BASELINE_REPO_ID:-}"
BASELINE_FILENAME="${BASELINE_FILENAME:-final_model.zip}"
RESULTS_TSV="$(normalize_research_relative_path "${RESULTS_TSV:-results.tsv}")"
RUNS_DIR="$(normalize_research_relative_path "${RUNS_DIR:-runs}")"
BEST_RUN_PATH="$(normalize_research_relative_path "${BEST_RUN_PATH:-best_run.json}")"
TIME_BUDGET_SECONDS="${TIME_BUDGET_SECONDS:-1800}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-5000000}"
N_ENVS="${N_ENVS:-4}"
N_STEPS="${N_STEPS:-128}"
BATCH_SIZE="${BATCH_SIZE:-128}"
N_EPOCHS="${N_EPOCHS:-1}"
LR="${LR:-1e-5}"
GAMMA="${GAMMA:-0.995}"
CLIP_RANGE="${CLIP_RANGE:-0.05}"
ENT_COEF="${ENT_COEF:-0.002}"
ENT_COEF_FINAL="${ENT_COEF_FINAL:-0.0002}"
REWARD_PRESET="${REWARD_PRESET:-efficiency_v2_infogain}"
ENEMY_MOVE_PROB="${ENEMY_MOVE_PROB:-0.02}"
ENEMY_MOVE_MAX="${ENEMY_MOVE_MAX:-3}"
EVAL_FREQ="${EVAL_FREQ:-10000}"
EVAL_EPISODES="${EVAL_EPISODES:-10}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-auto}"
USE_SUBPROC="${USE_SUBPROC:-0}"
FIRE_ONLY="${FIRE_ONLY:-0}"
USE_REWARD_NORM="${USE_REWARD_NORM:-1}"
PROGRESS_BAR="${PROGRESS_BAR:-0}"
LR_SCHEDULE="${LR_SCHEDULE:-constant}"

resolve_hub_script="${SCRIPT_DIR}/research/resolve_hub_model.py"
if [[ -z "${BASELINE_MODEL}" && -n "${BASELINE_REPO_ID}" ]]; then
  echo "Resolving baseline checkpoint from Hub: ${BASELINE_REPO_ID}/${BASELINE_FILENAME}"
  BASELINE_MODEL="$("${PYTHON_EXE}" "${resolve_hub_script}" --repo-id "${BASELINE_REPO_ID}" --filename "${BASELINE_FILENAME}" | tail -n 1 | tr -d '\r')"
  if [[ -z "${BASELINE_MODEL}" ]]; then
    echo "Hub baseline resolution returned an empty path." >&2
    exit 1
  fi
fi

BEST_RUN_FULL_PATH=""
if [[ -n "${BEST_RUN_PATH}" ]]; then
  BEST_RUN_FULL_PATH="${SCRIPT_DIR}/research/${BEST_RUN_PATH}"
fi
if [[ -z "${BASELINE_MODEL}" && -n "${BEST_RUN_FULL_PATH}" && -f "${BEST_RUN_FULL_PATH}" ]]; then
  BASELINE_MODEL="$(resolve_best_run_model "${PYTHON_EXE}" "${BEST_RUN_FULL_PATH}" | tail -n 1 | tr -d '\r')"
fi

if [[ -z "${DESCRIPTION}" ]]; then
  baseline_label="scratch"
  if [[ -n "${BASELINE_MODEL}" ]]; then
    baseline_label="finetune"
  fi
  DESCRIPTION="${baseline_label} lr=${LR} n_envs=${N_ENVS} n_steps=${N_STEPS} batch=${BATCH_SIZE} reward=${REWARD_PRESET}"
fi

train_args=(
  --total_timesteps "${TOTAL_TIMESTEPS}"
  --n_envs "${N_ENVS}"
  --n_steps "${N_STEPS}"
  --batch_size "${BATCH_SIZE}"
  --n_epochs "${N_EPOCHS}"
  --gamma "${GAMMA}"
  --clip_range "${CLIP_RANGE}"
  --lr "${LR}"
  --ent_coef "${ENT_COEF}"
  --ent_coef_final "${ENT_COEF_FINAL}"
  --reward_preset "${REWARD_PRESET}"
  --eval_freq "${EVAL_FREQ}"
  --n_eval_episodes "${EVAL_EPISODES}"
  --seed "${SEED}"
  --device "${DEVICE}"
  --lr_schedule "${LR_SCHEDULE}"
  --enemy_move_prob "${ENEMY_MOVE_PROB}"
  --enemy_move_max "${ENEMY_MOVE_MAX}"
)

if [[ "${USE_REWARD_NORM}" != "0" ]]; then
  train_args+=(--use_reward_norm)
fi
if [[ "${USE_SUBPROC}" != "0" ]]; then
  train_args+=(--use_subproc)
fi
if [[ "${PROGRESS_BAR}" != "0" ]]; then
  train_args+=(--progress_bar)
fi
if [[ "${FIRE_ONLY}" != "0" ]]; then
  train_args+=(--fire_only)
else
  train_args+=(--no_fire_only)
fi
if [[ -n "${BASELINE_MODEL}" ]]; then
  train_args+=(--load_model "${BASELINE_MODEL}")
fi

command=(
  research/run_experiment.py
  --tag "${TAG}"
  --description "${DESCRIPTION}"
  --results_tsv "${RESULTS_TSV}"
  --runs_dir "${RUNS_DIR}"
  --max_wall_time_seconds "${TIME_BUDGET_SECONDS}"
  --python "${PYTHON_EXE}"
  --best_run_path "${BEST_RUN_PATH}"
  --
)
command+=("${train_args[@]}")

echo "=== RL Autoresearch ==="
echo "python       : ${PYTHON_EXE}"
echo "tag          : ${TAG}"
if [[ -n "${BASELINE_MODEL}" ]]; then
  echo "baseline     : ${BASELINE_MODEL}"
else
  echo "baseline     : <scratch>"
fi
if [[ -n "${BASELINE_REPO_ID}" ]]; then
  echo "baseline_hub : ${BASELINE_REPO_ID}/${BASELINE_FILENAME}"
fi
echo "time_budget  : ${TIME_BUDGET_SECONDS} s"
echo "reward       : ${REWARD_PRESET}"
echo "n_envs       : ${N_ENVS}"
echo "n_steps      : ${N_STEPS}"
echo "batch_size   : ${BATCH_SIZE}"
echo "seed         : ${SEED}"
echo "device       : ${DEVICE}"
echo "eval         : every ${EVAL_FREQ} steps x ${EVAL_EPISODES} episodes"
echo "results_tsv  : ${RESULTS_TSV}"
echo "runs_dir     : ${RUNS_DIR}"
if [[ -n "${BEST_RUN_PATH}" ]]; then
  echo "best_run     : ${BEST_RUN_PATH}"
else
  echo "best_run     : <disabled>"
fi
echo

"${PYTHON_EXE}" "${command[@]}"
