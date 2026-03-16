#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

echo "=========================================="
echo "  Phase 1: Fire-Only"
echo "=========================================="
bash "${SCRIPT_DIR}/run_train.sh"

echo ""
echo "=========================================="
echo "  Phase 2: Fire + Sonar"
echo "=========================================="
bash "${SCRIPT_DIR}/run_train_full.sh"

echo ""
echo "=========================================="
echo "  Phase 3: Fire + Sonar + Enemy Move"
echo "=========================================="
bash "${SCRIPT_DIR}/run_train_phase3.sh"

echo ""
echo "=========================================="
echo "  All phases completed!"
echo "=========================================="
