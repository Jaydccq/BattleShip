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

sum_a=0; sum_b=0; wins_a=0; wins_b=0; n=0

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

    echo "  A (phase4): ${shots_a}  |  B (phase5a): ${shots_b}"

    sum_a=$(echo "$sum_a + $shots_a" | bc)
    sum_b=$(echo "$sum_b + $shots_b" | bc)

    if (( $(echo "$shots_b < $shots_a" | bc -l) )); then
        wins_b=$((wins_b + 1))
        echo "  -> B wins"
    elif (( $(echo "$shots_a < $shots_b" | bc -l) )); then
        wins_a=$((wins_a + 1))
        echo "  -> A wins"
    else
        echo "  -> tie"
    fi
    n=$((n + 1))
done

avg_a=$(echo "scale=2; $sum_a / $n" | bc)
avg_b=$(echo "scale=2; $sum_b / $n" | bc)

echo ""
echo "============================================================"
echo "  Summary across ${n} seeds"
printf "  %-12s  avg_shots=%-8s  wins=%d/%d\n" "Model A" "$avg_a" "$wins_a" "$n"
printf "  %-12s  avg_shots=%-8s  wins=%d/%d\n" "Model B" "$avg_b" "$wins_b" "$n"
echo "============================================================"
