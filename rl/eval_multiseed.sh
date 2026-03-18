#!/usr/bin/env bash
# Compare two models across multiple seeds.
# Usage: bash rl/eval_multiseed.sh <model_a> <model_b>
# Example:
#   bash rl/eval_multiseed.sh \
#     /root/autodl-tmp/battleship_models_phase4/best_model/best_model \
#     /root/autodl-tmp/battleship_models_phase5a/best_model/best_model
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODEL_A="${1:?Usage: $0 <model_a> <model_b>}"
MODEL_B="${2:?Usage: $0 <model_a> <model_b>}"
SEEDS="${SEEDS:-0 1 2 3 4}"
N_GAMES="${N_GAMES:-500}"

cd "${SCRIPT_DIR}"

echo "============================================================"
echo "  Multi-seed comparison"
echo "  Model A: ${MODEL_A}"
echo "  Model B: ${MODEL_B}"
echo "  Seeds: ${SEEDS}  |  Games per seed: ${N_GAMES}"
echo "============================================================"

wins_a=0; wins_b=0; n=0
declare -a shots_a_arr shots_b_arr

for seed in ${SEEDS}; do
    echo ""
    echo "--- Seed ${seed} ---"

    shots_a=$(python -m evaluation.evaluate \
        --model_path "${MODEL_A}" --no_fire_only \
        --n_games "${N_GAMES}" --seed "${seed}" 2>/dev/null \
        | awk '/^ppo/ {print $5}')

    shots_b=$(python -m evaluation.evaluate \
        --model_path "${MODEL_B}" --no_fire_only \
        --n_games "${N_GAMES}" --seed "${seed}" 2>/dev/null \
        | awk '/^ppo/ {print $5}')

    echo "  A: ${shots_a}  |  B: ${shots_b}"

    shots_a_arr+=("$shots_a")
    shots_b_arr+=("$shots_b")

    # Use python for float comparison (no bc dependency)
    result=$(python3 -c "
a, b = float('${shots_a}'), float('${shots_b}')
print('B' if b < a else ('A' if a < b else 'tie'))
")
    echo "  -> ${result} wins"
    [[ "$result" == "B" ]] && wins_b=$((wins_b + 1))
    [[ "$result" == "A" ]] && wins_a=$((wins_a + 1))
    n=$((n + 1))
done

python3 -c "
import sys
a_vals = [float(x) for x in '${shots_a_arr[*]}'.split()]
b_vals = [float(x) for x in '${shots_b_arr[*]}'.split()]
print()
print('============================================================')
print(f'  Summary across ${n} seeds')
print(f'  Model A  avg_shots={sum(a_vals)/len(a_vals):.2f}  wins=${wins_a}/${n}')
print(f'  Model B  avg_shots={sum(b_vals)/len(b_vals):.2f}  wins=${wins_b}/${n}')
print('============================================================')
"
